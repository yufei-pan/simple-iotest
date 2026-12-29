#!/usr/bin/env python3
import argparse
import array
import collections
import csv
import datetime
import errno
import functools
import hashlib
import heapq
import itertools
import json
import math
import multiprocessing
import os
import random
import re
import shutil
import signal
import socket
import stat
import struct
import subprocess
import sys
import threading
import time
import traceback
import urllib.parse
import urllib.request
import zlib

try:
	import fcntl
except ImportError:
	# Windows has no fcntl
	fcntl = None
try:
	import resource
except ImportError:
	# nor this
	resource = None

numpy_available = False
try:
	import numpy as np # type: ignore
	from numpy.random import SFC64, Generator # type: ignore
	numpy_available = True
except ImportError:
	numpy_available = False

version = '3.76.0'
COMMIT_DATE = '2026-12-28'
__version__ = version

# --------------------------------
# TeeLogger Inline print only
# the levels iotest prints at; any other prints plain
LEVEL_COLORS = {'warning': '\033[93m', 'error': '\033[93m', 'critical': '\033[91m'}
COLOR_END = '\033[0m'

def show_any_text():
	# what stdout's encoding cannot show (a -d whose name is not valid text; anything but ASCII under some locales) is
	# printed as an escape, as Python does on stderr: it is no reason to end a run. Python 3.6 cannot do that. Where stdout
	# has another rule it keeps it: in the C and POSIX locales (cron) such a name comes out as the bytes that it has
	if getattr(sys.stdout, 'errors', None) == 'strict' and hasattr(sys.stdout, 'reconfigure'):
		sys.stdout.reconfigure(errors='backslashreplace')

def printWithColor(msg, level = 'info'):
	color = LEVEL_COLORS.get(level)
	print(color + msg + COLOR_END if color else msg)

def worker_log(msg, level='info', quiet=False):
	if quiet:
		return
	printWithColor(msg, level)

def version_at_least(version_text, minimum):
	# compare as integer tuples, not floats: 6.100 is newer than 6.34; a version that does not parse raises ValueError
	return tuple(int(part) for part in version_text.split('.')) >= tuple(int(part) for part in minimum.split('.'))

# ------------------------------
try:
	import Tee_Logger # type: ignore
	if not version_at_least(Tee_Logger.version, '6.34'):
		raise ImportError(f"Tee_Logger {Tee_Logger.version} is older than 6.34")
except Exception:
	class Tee_Logger:
		version = '0.1 inline'
		class teeLogger:
			# what iotest calls of tee-logger: it prints, and logs nothing
			def __init__(self, suppressPrintout=False, noLog=False, **_):
				self.currentDateTime = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
				self.logFileName = '/dev/null'
				self.suppressPrintout = suppressPrintout
				if not noLog:
					print('Using inline logger, forcing noLog...', file=sys.stderr)

			def teelog(self, msg, level):
				if not self.suppressPrintout:
					printWithColor(msg, level)

			def teeprint(self, msg):
				self.teelog(msg, 'info')

			def teeerror(self, msg):
				self.teelog(msg, 'error')

			def info(self, msg):
				pass

# ------------------------------
# Stopping: only the main process acts on Ctrl+C, SIGTERM and SIGHUP. It ends the other processes of its run and then
# cleans up after them, whatever they were at, so none of them needs an orderly end.
STOP_SIGNALS = [getattr(signal, name) for name in ('SIGINT', 'SIGTERM', 'SIGHUP') if hasattr(signal, name)]

def handle_stop_signals(handler):
	for stop_signal in STOP_SIGNALS:
		# one that is ignored stays ignored (nohup)
		if signal.getsignal(stop_signal) != signal.SIG_IGN:
			signal.signal(stop_signal, handler)

def end_with_parent():
	# in each process that the main one starts. A signal to the whole group ends it at once, but for Ctrl+C, which is left to
	# the main process. And it ends as soon as that one is gone, whatever ended it (SIGKILL and the OOM killer too), in a
	# thread that sleeps until then. Python 3.6 and 3.7 cannot tell: there a worker goes on to the end of its pass
	signal.signal(signal.SIGINT, signal.SIG_IGN)
	handle_stop_signals(signal.SIG_DFL)
	parent = multiprocessing.parent_process() if sys.version_info >= (3, 8) else None
	if parent is None:
		return
	def watch():
		parent.join()
		os._exit(1)
	try:
		threading.Thread(target=watch, daemon=True).start()
	except RuntimeError:
		# no thread to be had (ulimit -u): the run matters more
		pass

class Process(multiprocessing.Process):
	# a worker. What its target returns comes back as its result, through a pipe of its own: no other process stands between
	# them, and no lock that a killed worker could keep from the others
	result = None

	def start(self):
		self.reader, self.writer = multiprocessing.Pipe(duplex=False)
		super().start()
		# only the worker has this end now, so that the pipe ends with it
		self.writer.close()

	def run(self):
		end_with_parent()
		show_any_text()
		self.reader.close()
		result = self._target(*self._args)
		try:
			self.writer.send(result)
		except BrokenPipeError:
			# the main process is gone, which Python 3.6 and 3.7 cannot tell before this: nobody is left to read it
			pass

	def finish(self):
		# in the main process: waits until the worker has ended, with its result, or None when it was killed or failed. A
		# second at a time: on Windows Ctrl+C does not wake a wait without an end, and elsewhere a signal that another thread
		# of this process takes does not
		try:
			while self.is_alive() and not self.reader.poll(1):
				pass
			if self.reader.poll():
				self.result = self.reader.recv()
		except (EOFError, OSError):
			# it has ended without a result, or in the middle of one (Windows says so when it is asked, not when it is read)
			pass
		self.reader.close()
		while self.is_alive():
			self.join(1)

# the open files of a run beside those of its workers: up to 12 were seen (Linux, Python 3.6, 3.11 and 3.14, fork and
# fork server, with and without tee-logger's log files), and a few more for what the caller holds
OTHER_OPEN_FILES = 16

def allow_open_files(process_count):
	# raises the soft limit on open files (ulimit -n: 1024 on most hosts, 256 on macOS) as far as this many workers need and
	# the hard one lets it: three for each here (its pipe, and two of multiprocessing's own), and a few for everything else,
	# also in a forked worker, which has copies of all of them. Not further: macOS refuses "unlimited".
	# Returns how many of them the limit then has room for
	if resource is None:
		return process_count
	needed = 3 * process_count + 64
	soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
	if soft != resource.RLIM_INFINITY and soft < needed:
		try:
			resource.setrlimit(resource.RLIMIT_NOFILE, (needed if hard == resource.RLIM_INFINITY else min(needed, hard), hard))
		except (OSError, ValueError):
			# macOS allows no more than its kern.maxfilesperproc
			pass
		soft = resource.getrlimit(resource.RLIMIT_NOFILE)[0]
	if soft == resource.RLIM_INFINITY:
		return process_count
	# multiprocessing holds two of each worker's from Python 3.8 on, one before
	return min(process_count, (soft - OTHER_OPEN_FILES) // (3 if sys.version_info >= (3, 8) else 2))

def end_processes(processes):
	# by SIGKILL, which no process can miss: Python drops a SIGTERM that a process gets right after it was forked
	live = [p for p in processes if p.is_alive()]
	for p in live:
		if hasattr(p, 'kill'):
			p.kill()
		else:
			# Python 3.6
			os.kill(p.pid, getattr(signal, 'SIGKILL', signal.SIGTERM))
	for p in live:
		p.join()

# the signal that has stopped the run, once one has
stopped_by = None
# while a process is started, a stop waits
starting = False

def stop_run(signum, frame):
	# raises where the main process is, so every clean-up on the way out runs. Once: timeout(1) signals the process and then
	# its group, and the second signal would cut the clean-up short. Another Ctrl+C does cut it short
	global stopped_by
	first = stopped_by is None
	if first or signum == signal.SIGINT:
		stopped_by = signum
		if not (first and starting):
			check_stopped()

def check_stopped():
	if stopped_by == signal.SIGINT:
		# without what it interrupted: a start that the signal broke is no error of its own
		raise KeyboardInterrupt from None
	if stopped_by is not None:
		sys.exit(128 + stopped_by)

def start_process(process):
	# a stop raised in the middle would be lost (Python drops it in the hooks that run around a fork), or the new process
	# would be, before anything here knows it and can end it. So it waits until the start is done, or has failed: the signal
	# may have ended the new process too
	global starting
	starting = True
	try:
		process.start()
	finally:
		starting = False
		check_stopped()

def to_the_end(clean_up, *args):
	# a stop (a signal, Ctrl+C) that comes while files are deleted: the rest is deleted all the same, and then the run
	# ends. A second Ctrl+C does cut it short
	try:
		clean_up(*args)
	except (KeyboardInterrupt, SystemExit):
		clean_up(*args)
		raise

# ------------------------------
def format_bytes(size, use_1024_bytes=True):
	# a byte count for the report: 1536 -> '1.50 Ki', or with use_1024_bytes=False 1500 -> '1.50 K'
	power = 2**10 if use_1024_bytes else 10**3
	labels = ('', 'Ki', 'Mi', 'Gi', 'Ti', 'Pi') if use_1024_bytes else ('', 'K', 'M', 'G', 'T', 'P')
	n = 0
	while size >= power:
		size /= power
		n += 1
	return f"{size:.2f} {labels[n]}"

# how much of a buffer is generated at a time. Python's own generator holds three chunks beside the buffer, numpy's one:
# with 16 MiB (until 3.73.0) that was 49 and 18 MiB a worker, and slower (0.36 against 0.55 GiB/s, 0.9 to 1.5 against 1.4
# to 1.8 with numpy; Python 3.14 and 3.12, 2026-12-27). Below 1 MiB there is nothing more to gain
GEN_CHUNK = 2**20

def almost_urandom(n):
	# fill one buffer chunk by chunk: generating it in one go briefly holds a
	# second full-size copy (numpy array + .tobytes(), or big int + to_bytes)
	buf = bytearray(n)
	view = memoryview(buf)
	rng_sf = Generator(SFC64()) if numpy_available else None
	for offset in range(0, n, GEN_CHUNK):
		size = min(GEN_CHUNK, n - offset)
		if rng_sf is not None:
			view[offset:offset + size] = rng_sf.bit_generator.random_raw((size + 7) // 8).view('uint8')[:size]
		else:
			view[offset:offset + size] = random.getrandbits(8 * size).to_bytes(size, 'big')
	return buf

UNIQUE_STAMP_INTERVAL = 512
UNIQUE_TAG = struct.Struct('<QQQ')
# numpy stamps a buffer in one call but takes about 2 µs to set it up, the struct loop about 0.04 µs a block: numpy
# is faster from about 56 blocks (measured with numpy 2 on Python 3.13), so smaller -bs chunks, stamped inside the
# timed write, use the loop
STAMP_NUMPY_MIN_BLOCKS = 64

def stamp_unique(buf, worker_id, file_index, first_block=0):
	# Workers reuse one buffer for all their files. Overwrite the start of every
	# 512-byte block with (file, block, worker) so no two blocks of the run match,
	# which dedup storage could otherwise keep a single physical copy of. The block
	# number matters with -z, where everything after the tag is zeros. The file
	# index goes first so a final block shorter than the tag still differs.
	# buf starts at block first_block of the file (with -bs it holds one chunk).
	size = len(buf)
	full_blocks = size // UNIQUE_STAMP_INTERVAL
	if numpy_available and full_blocks >= STAMP_NUMPY_MIN_BLOCKS:
		tags = np.empty((full_blocks, 3), dtype='<u8')
		tags[:, 0] = file_index
		tags[:, 1] = np.arange(first_block, first_block + full_blocks, dtype='<u8')
		tags[:, 2] = worker_id
		blocks = np.frombuffer(buf, dtype=np.uint8)[:full_blocks * UNIQUE_STAMP_INTERVAL]
		blocks.reshape(full_blocks, UNIQUE_STAMP_INTERVAL)[:, :UNIQUE_TAG.size] = tags.view(np.uint8).reshape(full_blocks, UNIQUE_TAG.size)
	else:
		for block in range(full_blocks):
			UNIQUE_TAG.pack_into(buf, block * UNIQUE_STAMP_INTERVAL, file_index, first_block + block, worker_id)
	tail = size - full_blocks * UNIQUE_STAMP_INTERVAL
	if tail:
		start = full_blocks * UNIQUE_STAMP_INTERVAL
		length = min(tail, UNIQUE_TAG.size)
		memoryview(buf)[start:start + length] = UNIQUE_TAG.pack(file_index, first_block + full_blocks, worker_id)[:length]

def stamp_chunk(chunk, offset, worker_id, file_index):
	# with -bs a file is stamped one chunk at a time, at its offset in the file; the tags land
	# at the offsets whole-file stamping uses, so every 512-byte block has its own tag, and on
	# the same bytes of the reused chunk pool (chunk_span()), but the previous file's CRC trailer
	# stays in the pool, so with -z -u --verify -bs the bytes between tags are not all zeros. A chunk
	# that starts inside a 512-byte block (a -bs that is not a multiple of 512) first finishes
	# the tag the previous one began
	block, into = divmod(offset, UNIQUE_STAMP_INTERVAL)
	if into:
		rest = UNIQUE_TAG.pack(file_index, block, worker_id)[into:into + len(chunk)]
		chunk[:len(rest)] = rest
		skip = UNIQUE_STAMP_INTERVAL - into
		if skip >= len(chunk):
			return
		chunk = chunk[skip:]
		block += 1
	stamp_unique(chunk, worker_id, file_index, first_block=block)

def new_stamp_id():
	# random rather than the PID: PIDs get reused, and with -z a reused one would
	# rebuild the exact blocks of files an earlier run left on the same storage
	return int.from_bytes(os.urandom(8), 'little')

def effective_block_size(block_size, file_size):
	# a block at least as large as the file is one call per file, the same as no block size
	if block_size is None or block_size >= file_size:
		return None
	return int(block_size)

# With -bs a worker writes the chunks of its files from one pool of file content, CHUNK_POOL_SIZE and one block (or
# the file size if smaller), each chunk from its own place in it (chunk_span()): a file is not one block repeated,
# which storage that compresses (ZFS, btrfs, arrays) would store in a fraction of the bytes, inflating the figures.
# 16 MiB is ZFS's largest recordsize, the largest unit any of them compresses on its own
CHUNK_POOL_SIZE = 16 * 2**20

def content_size(file_size, block_size):
	# the file content a worker holds and writes from: the whole file, or with -bs its chunk pool
	if block_size is None:
		return file_size
	return min(file_size, CHUNK_POOL_SIZE + block_size)

def chunk_span(buffer_size, block_size, file_size, stamped):
	# each chunk starts in the buffer at its offset in the file modulo this: in a buffer that holds the file at
	# its own place, in a one-block one at the start. In a chunk pool it is the number of places a whole block
	# can start, CHUNK_POOL_SIZE + 1 (CHUNK_POOL_SIZE with -u), so a byte of the pool comes back in the file only
	# a multiple of the span later, at least 16 MiB: no compression record (ZFS's, up to 16 MiB; btrfs's, 128 KiB;
	# an array's) contains a repeat, nor do consecutive chunks. One modulo per chunk is all the timed write does for it
	if buffer_size >= file_size:
		return max(file_size, 1)
	span = buffer_size - block_size + 1
	if stamped:
		# -u stamps each chunk in place at the file's 512-byte blocks: a whole number of them puts every tag on
		# the same bytes of the pool, so stamping never leaves earlier chunks' tags in the data
		span -= span % UNIQUE_STAMP_INTERVAL
	elif span % 2 == 0:
		# odd, so each time the file comes round the pool its bytes sit at another place in the file's
		# 512-byte blocks, which deduplicating storage compares
		span -= 1
	return max(span, 1)

VERIFY_TRAILER = struct.Struct('<I')

class CrcTrailer:
	# --verify: a file's last 4 bytes hold the CRC-32 of every byte before them, so any later
	# read can check the file without stored state. Fed one file's chunks in order: with -bs
	# the CRC runs across chunks, and a block smaller than the trailer splits it.
	def __init__(self, file_size):
		self.data_end = file_size - VERIFY_TRAILER.size
		self.crc = 0
		self.stored = bytearray(VERIFY_TRAILER.size)

	def add(self, chunk, offset):
		# counts the chunk's data bytes; returns where its trailer part starts in it and in the trailer
		split = min(max(self.data_end - offset, 0), len(chunk))
		self.crc = zlib.crc32(chunk[:split], self.crc) & 0xffffffff
		return split, offset + split - self.data_end

	def seal(self, chunk, offset):
		split, into = self.add(chunk, offset)
		if split < len(chunk):
			# every byte before the trailer has been counted by now
			chunk[split:] = VERIFY_TRAILER.pack(self.crc)[into:into + len(chunk) - split]

	def check(self, chunk, offset):
		split, into = self.add(chunk, offset)
		if split < len(chunk):
			self.stored[into:into + len(chunk) - split] = chunk[split:]

	def mismatch(self, file_name):
		stored = VERIFY_TRAILER.unpack(self.stored)[0]
		if stored == self.crc:
			return None
		return f"verify failed: {file_name}: CRC-32 mismatch (stored 0x{stored:08x}, computed 0x{self.crc:08x})"

class FileContent:
	# what a worker writes, reused for all its files: the whole file, or with -bs its chunk pool (content_size()).
	# Made on first use, or by prepare() before the start barrier; a read worker never holds it
	def __init__(self, file_size, zeros, unique, stamp_id, block_size=None, verify=False, process_count=0):
		self.file_size = file_size
		self.zeros = zeros
		self.unique = unique
		self.stamp_id = stamp_id
		self.block_size = block_size
		self.verify = verify
		self.process_count = process_count
		self.content = None

	def prepare(self):
		if self.content is None:
			self.content = make_file_content(content_size(self.file_size, self.block_size), self.zeros, self.unique)

	def write(self, file_name, index, quiet=False, folder=None):
		self.prepare()
		stamp = None
		seal = None
		# the upper half of the tags' file number says how many processes have files where not all of -pc do (written_by())
		file_index = index + (self.process_count << 32)
		if self.unique and self.block_size:
			# the pool is reused for every chunk, so each one is stamped as it goes out, inside the timed write
			stamp = functools.partial(stamp_chunk, worker_id=self.stamp_id, file_index=file_index)
		elif self.unique:
			stamp_unique(self.content, self.stamp_id, file_index)
		# the CRC covers the stamps, so it comes after them: per chunk inside the timed write, or here before it
		if self.verify and self.block_size:
			seal = CrcTrailer(self.file_size).seal
		elif self.verify:
			CrcTrailer(self.file_size).seal(memoryview(self.content), 0)
		return create_file(file_name, self.content, self.file_size, quiet=quiet, block_size=self.block_size, stamp=stamp, seal=seal, folder=folder)

def make_file_content(file_size, zeros, unique):
	if zeros:
		# stamp_unique edits the buffer in place, so -u needs a mutable one
		return bytearray(file_size) if unique else b'\x00' * file_size
	return almost_urandom(file_size)

def link_makers():
	# the uids whose links a worker's directory may be: root's, that of the user who runs iotest, and under sudo its
	# caller's, which sudo itself puts into SUDO_UID
	uids = {0, os.geteuid()}
	caller = os.environ.get('SUDO_UID', '')
	if re.fullmatch('[0-9]+', caller):
		uids.add(int(caller))
	return uids

# A test file is always a file of its own, in a folder of its own: iotest writes to a regular file that has no other
# name, in the worker's own folder, and puts a new file in the place of anything else. The same goes for the result
# files in -d
class WorkFolder:
	# a worker's directory below one of the -d directories, held open: the test files are made in the open folder, and
	# what a run left is removed from it, by plain names. Each folder on the way is opened in the one above it. One that is
	# a link is followed when one of link_makers() made it (worker directories on several disks); anybody else's is an
	# error. The operations that a pass times go by path, as a program's do, once its worker has opened the folder.
	# Windows has no such calls: there everything goes by path
	by_descriptor = os.open in os.supports_dir_fd
	# O_PATH (Linux) and O_SEARCH (macOS) need no permission to list a folder, which a shared scratch directory may not give
	flags = getattr(os, 'O_PATH', getattr(os, 'O_SEARCH', os.O_RDONLY)) | getattr(os, 'O_DIRECTORY', 0)

	def __init__(self, directory, work_dir, make=False):
		self.path = work_dir
		self.fd = None
		if not self.by_descriptor:
			if make:
				os.makedirs(work_dir, exist_ok=True)
			return
		self.fd = os.open(directory, self.flags)
		try:
			for name in os.path.relpath(work_dir, directory).split(os.sep):
				self.step_into(name, make)
		except OSError as e:
			self.close()
			e.filename = work_dir
			raise

	def step_into(self, name, make):
		try:
			inner = self.open_folder(name)
		except FileNotFoundError:
			if not make:
				raise
			try:
				os.mkdir(name, dir_fd=self.fd)
			except FileExistsError:
				# another worker made it meanwhile (the one tree of a simultaneous run)
				pass
			inner = self.open_folder(name)
		self.close()
		self.fd = inner

	def open_folder(self, name):
		try:
			return os.open(name, self.flags | os.O_NOFOLLOW, dir_fd=self.fd)
		except OSError as e:
			if e.errno not in (errno.ENOTDIR, errno.ELOOP):
				raise
			st = os.lstat(name, dir_fd=self.fd)
			if not stat.S_ISLNK(st.st_mode):
				raise
		# a link. With O_PATH (Linux) it is held open itself, so the one that is followed is the one whose owner was looked
		# at. macOS has none: there it is opened by its name right after the look (docs/limitations.md)
		link = os.open(name, os.O_PATH | os.O_NOFOLLOW, dir_fd=self.fd) if hasattr(os, 'O_PATH') else None
		try:
			if link is not None:
				st = os.fstat(link)
			if st.st_uid not in link_makers():
				raise OSError(errno.ELOOP, f'{name} is a link that belongs to uid {st.st_uid} and is not followed when uid {os.geteuid()} '
					'runs iotest. Give its target with -d instead')
			if st.st_nlink > 1:
				# the second name could be anybody's, where hard links to others' files are allowed
				raise OSError(errno.ELOOP, f'{name} is a link with a second name, which is not followed. Give its target with -d instead')
			return os.open(name if link is None else os.readlink('', dir_fd=link), self.flags, dir_fd=self.fd)
		finally:
			if link is not None:
				os.close(link)

	def close(self):
		if self.fd is not None:
			os.close(self.fd)
			self.fd = None

	def __enter__(self):
		return self

	def __exit__(self, *_):
		self.close()

	def names(self):
		if self.fd is None:
			return os.listdir(self.path)
		# a descriptor made with O_PATH cannot be listed itself
		fd = os.open('.', os.O_RDONLY, dir_fd=self.fd)
		try:
			return os.listdir(fd)
		finally:
			os.close(fd)

	def remove(self, name, remove=os.remove):
		# what is not there, or cannot go, stays
		try:
			remove(os.path.join(self.path, name) if self.fd is None else name, dir_fd=self.fd)
		except OSError:
			pass

# not on Windows. O_NONBLOCK is for the open() alone: one of a pipe that nobody reads would wait
OWN_FILE_FLAGS = getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_NONBLOCK', 0)

def own_file_opener(folder, path, flags):
	# for open(path, 'w', opener=...), with folder a WorkFolder that path is in, or None. A file that is there is emptied
	# and written again, as open() does. It runs once a file inside the timed pass, so it asks the system for no more
	# than it needs: the sync figures of small files show it
	dir_fd = None if folder is None else folder.fd
	name = path if dir_fd is None else path.rpartition(os.sep)[2]
	flags = flags & ~os.O_TRUNC | OWN_FILE_FLAGS
	fd = None
	try:
		try:
			fd = os.open(name, flags, 0o666, dir_fd=dir_fd)
		except OSError as e:
			# a link, or a pipe
			if e.errno not in (errno.ELOOP, errno.ENXIO):
				raise
		if fd is not None:
			found = os.fstat(fd)
			if stat.S_ISREG(found.st_mode) and found.st_nlink <= 1:
				if found.st_size:
					os.ftruncate(fd, 0)
			else:
				os.close(fd)
				fd = None
		if fd is None:
			os.unlink(name, dir_fd=dir_fd)
			fd = os.open(name, flags | os.O_EXCL, 0o666, dir_fd=dir_fd)
	except OSError as e:
		# the whole path in the error text, not the name in the folder
		e.filename = path
		raise
	if OWN_FILE_FLAGS:
		os.set_blocking(fd, True)
	return fd

# A single read()/write() may transfer less than asked: Linux caps one call at
# this many bytes (MAX_RW_COUNT, 2 GiB - 4 KiB) and macOS rejects anything over
# INT_MAX with EINVAL, so large files are moved in chunks of at most this size.
MAX_IO_CHUNK = 0x7ffff000

def disable_os_cache(fd):
	# macOS has no posix_fadvise; F_NOCACHE keeps its pages out of the cache instead
	# (set on the write fd too, so a read cannot hit pages the write left cached)
	no_cache = getattr(fcntl, 'F_NOCACHE', None)
	if no_cache is None:
		return
	try:
		fcntl.fcntl(fd, no_cache, 1)
	except OSError:
		pass

def drop_cached_pages(fd, quiet):
	try:
		if os.name == 'posix':
			# 0: up to the end. Given the size, Linux 4.7 to 4.15 (Ubuntu 18.04, the first SLES 15) keeps the last page when the
			# file does not fill it, all of a small file
			os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
	except (AttributeError, OSError):
		# AttributeError: macOS is posix but has no posix_fadvise
		worker_log('Failed to posix_fadvise', level='warning', quiet=quiet)

def failed_op(e, quiet):
	# what a file helper returns when its op fails: (None, the error text), logged with its traceback
	worker_log(str(e), level='error', quiet=quiet)
	worker_log(traceback.format_exc(), level='error', quiet=quiet)
	return None, f'{type(e).__name__}: {e}'

def file_chunks(buffer, file_size, block_size, stamped=False):
	# (offset in the file, view) for each part of the file one write/read is asked for: the whole file at once,
	# or with -bs block_size bytes at a time, each from its place in the buffer (chunk_span()). stamped: each
	# chunk is stamped in place before it is written. Set up when called, so callers call it before their timer
	view = memoryview(buffer)
	# max(): an empty file still needs a non-zero range() step
	step = block_size or max(file_size, 1)
	span = chunk_span(len(view), step, file_size, stamped)

	def chunks():
		for offset in range(0, file_size, step):
			start = offset % span
			yield offset, view[start:start + min(step, file_size - offset)]
	return chunks()

def write_chunk(f, chunk, offset, file_name, file_size):
	# a write the OS refuses fails the op on its first error: a retry would make the same call again
	written = 0
	while written < len(chunk):
		part = chunk[written:written + MAX_IO_CHUNK]
		n = os.writev(f.fileno(), [part]) if os.name == 'posix' else os.write(f.fileno(), part)
		if not n:
			raise OSError(f"{file_name}: write stopped after {offset + written} of {file_size} bytes")
		written += n

def read_chunk(f, chunk, offset, file_name, file_size):
	got = 0
	while got < len(chunk):
		part = chunk[got:got + MAX_IO_CHUNK]
		n = os.readv(f.fileno(), [part]) if os.name == 'posix' else f.readinto(part)
		if not n:
			raise OSError(f"{file_name}: read hit end of file after {offset + got} of {file_size} bytes")
		got += n

def create_file(file_name, file_content, file_size, quiet=False, block_size=None, stamp=None, seal=None, folder=None):
	# with block_size, each chunk is a view into file_content, a chunk pool (file_chunks()); stamp(chunk, offset)
	# marks each chunk for -u in place and then seal(chunk, offset) adds it to the --verify CRC, just before it is written
	try:
		with open(file_name, "wb", buffering=0, opener=functools.partial(own_file_opener, folder)) as f:
			disable_os_cache(f.fileno())
			chunks = file_chunks(file_content, file_size, block_size, stamped=stamp is not None)
			start_write_time = time.perf_counter()
			for offset, chunk in chunks:
				if stamp is not None:
					stamp(chunk, offset)
				if seal is not None:
					seal(chunk, offset)
				write_chunk(f, chunk, offset, file_name, file_size)
			os.fsync(f.fileno())
			end_write_time = time.perf_counter()
			# after the sync the pages are clean and can be dropped; before the write the file is empty
			drop_cached_pages(f.fileno(), quiet)
			return start_write_time,end_write_time
	except Exception as e:
		return failed_op(e, quiet)

def move_file(src, dst, quiet=False):
	start_move_time = time.perf_counter()
	try:
		os.rename(src, dst)
		end_move_time = time.perf_counter()
		return start_move_time,end_move_time
	except Exception as e:
		return failed_op(e, quiet)

def existing_size(path):
	# one stat: the size of a regular file, 0 for anything else or nothing
	try:
		st = os.stat(path)
	except OSError:
		return 0
	return st.st_size if stat.S_ISREG(st.st_mode) else 0

def read_file(file_name, file_size, quiet=False, buffer=None, block_size=None, verify=False):
	# workers pass one reused buffer; a fresh one costs a zero-fill per read (~150 ms/GiB)
	b = buffer if buffer is not None else bytearray(block_size or file_size)
	# check if file exists and size is correct: one stat, inside the timed pass
	try:
		if existing_size(file_name) != file_size:
			# the layout pass wrote every file that was not there, so this one went since, or its own write failed
			error = f"{file_name} is missing or not {file_size} bytes"
			worker_log(error, level='error', quiet=quiet)
			return None, error
		trailer = CrcTrailer(file_size) if verify else None
		with open(file_name, "rb", buffering=0) as f:
			disable_os_cache(f.fileno())
			drop_cached_pages(f.fileno(), quiet)
			chunks = file_chunks(b, file_size, block_size)
			start_read_time = time.perf_counter()
			for offset, chunk in chunks:
				read_chunk(f, chunk, offset, file_name, file_size)
				if trailer is not None and block_size:
					# the next chunk reuses the buffer, so the CRC is taken now, inside the timed read
					trailer.check(chunk, offset)
			end_read_time = time.perf_counter()
		if trailer is not None:
			if not block_size:
				# the whole file is in the buffer: check it after the timer, as the write sealed it before
				trailer.check(memoryview(b)[:file_size], 0)
			mismatch = trailer.mismatch(file_name)
			if mismatch:
				worker_log(mismatch, level='error', quiet=quiet)
				return None, mismatch
		return start_read_time,end_read_time
	except Exception as e:
		return failed_op(e, quiet)


def index_file(file_name, quiet=False):
	try:
		# index creates file_name.index folder, stat it, then delete it
		# create the index folder
		index_folder = file_name + '.index'
		start_index_time = time.perf_counter()
		os.makedirs(index_folder, exist_ok=True)
		# stat the index folder
		os.stat(index_folder)
		# delete the index folder
		os.rmdir(index_folder)
		end_index_time = time.perf_counter()
		return start_index_time,end_index_time
	except Exception as e:
		return failed_op(e, quiet)

def stat_file(file_name, quiet=False):
	start_stat_time = time.perf_counter()
	try:
		size = os.stat(file_name).st_size
		end_stat_time = time.perf_counter()
		return start_stat_time,end_stat_time,size
	except Exception as e:
		return failed_op(e, quiet) + (0,)

META_PHASES = ('create', 'stat', 'unlink')

def meta_dir_path(directory, counter_name):
	return os.path.join(directory, str(counter_name), 'meta')

def meta_file_path(directory, counter_name, index, file_count):
	return os.path.join(meta_dir_path(directory, counter_name), f"meta_{str(index + 1).zfill(len(str(file_count)))}")

def meta_file(phase, file_name, quiet=False):
	start = time.perf_counter()
	try:
		if phase == 'create':
			os.close(os.open(file_name, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644))
		elif phase == 'stat':
			os.stat(file_name)
		else:
			os.unlink(file_name)
		return start, time.perf_counter()
	except Exception as e:
		worker_log(f'{phase} {file_name}: {e}', level='error', quiet=quiet)
		return None, f'{type(e).__name__}: {e}'

def remove_meta_leftovers(folder):
	# untimed: files an interrupted run left behind would make O_EXCL creates fail
	for name in folder.names():
		if name.startswith('meta_'):
			folder.remove(name)

def remove_meta_dir(meta_dir):
	# the counter dir above it was made for the meta dir; rmdir leaves it alone if it still holds files
	try:
		os.rmdir(meta_dir)
		os.rmdir(os.path.dirname(meta_dir))
	except OSError:
		pass

def op_time(op_result):
	# helpers return (start, end, ...) on success and (None, error_text, ...) on failure;
	# a failed op keeps its error text in place of a duration so it never enters the timing stats
	start, end = op_result[0], op_result[1]
	if start is None:
		return end
	return end - start

def format_op(op, spec=''):
	if isinstance(op, str):
		return 'FAILED'
	return f'{op:{spec}} s'

def int_to_color(n, brightness_threshold=500):
	hash_value = hash(str(n))
	r = (hash_value >> 16) & 0xFF
	g = (hash_value >> 8) & 0xFF
	b = hash_value & 0xFF
	if (r + g + b) < brightness_threshold:
		return int_to_color(hash_value, brightness_threshold)
	return (r, g, b)

# op names; workers store an op as its index here, in one byte (the timeline's op column, random's result kinds)
OP_NAMES = ('write', 'read', 'move', 'stat', 'index', 'create', 'unlink')
OP_CODES = {op: code for code, op in enumerate(OP_NAMES)}

def results_record(samples, kinds=None, ended=None):
	# one worker's results of one pass, handed to the parent as one compact record: the durations as the
	# bytes of an array('d'), a failed op's as NaN with its error text in errors, each op's kind (an
	# OP_CODES byte) when the pass mixes them, and when the worker was done with its last op, in seconds from
	# the pass's start. Built after the last op, from the list the ops appended to
	try:
		durations = array.array('d', samples)
		errors = {}
	except TypeError:
		# some op failed: op_time() gave its error text
		errors = {position: sample for position, sample in enumerate(samples) if isinstance(sample, str)}
		durations = array.array('d', (math.nan if isinstance(sample, str) else sample for sample in samples))
	return (durations.tobytes(), None if kinds is None else bytes(kinds), errors, ended)

def pass_time(records):
	# a pass's wall time (a role's, in a simultaneous pass): until the last of its workers was done with its last
	# op, by the workers' own records, so neither the other role nor the workers' exit counts. None without records
	return max((ended for _, _, _, ended in records), default=None)

def result_samples(records, kind=None, every=1, offset=0):
	# the records' ops in arrival order as op_time() gave them (the duration, or the error text of a failed
	# op): all of them, every n-th from offset (comprehensive's write, move, stat and read of each file),
	# or those of one kind (random). Only the selected ops are converted, so taking a pass key by key
	# converts each duration once
	for durations, kinds, errors, _ in records:
		durations = memoryview(durations).cast('d')
		if kind is None:
			samples = durations[offset::every].tolist()
			for position, error in errors.items():
				if position >= offset and (position - offset) % every == 0:
					samples[(position - offset) // every] = error
		else:
			samples = [errors[position] if position in errors else durations[position]
				for position, op_kind in enumerate(kinds) if op_kind == kind]
		yield from samples

class OpTimeline:
	# one worker's ops of one pass in typed arrays (21 bytes an op), handed to the parent as one record
	def __init__(self, counter, base):
		self.counter = counter
		self.base = base
		self.ops = array.array('B')
		self.file_indexes = array.array('I')
		self.starts = array.array('d')
		self.durations = array.array('d')
		# position -> error text of the failed ops, whose duration is NaN
		self.errors = {}

	def add(self, op, file_index, attempt_start, result):
		# seconds from the pass's start barrier; a failed op has no start of its own, so it gets when the attempt began
		start, end = result[0], result[1]
		if start is None:
			self.errors[len(self.starts)] = end
			self.starts.append(attempt_start - self.base)
			self.durations.append(math.nan)
		else:
			self.starts.append(start - self.base)
			self.durations.append(end - start)
		self.ops.append(OP_CODES[op])
		self.file_indexes.append(file_index)

	def record(self):
		# plain bytes: pickle copies an array's data to bytes, and keeps that copy until the whole transfer ends
		return (self.counter, self.ops.tobytes(), self.file_indexes.tobytes(),
			self.starts.tobytes(), self.durations.tobytes(), self.errors)

def worker_color_log(color, msg, quiet=False):
	# each worker prints in its own color, so interleaved lines stay apart
	r, g, b = color
	worker_log(f'\033[38;2;{r};{g};{b}m{msg}\033[0m', quiet=quiet)

# The clock the parent gives workers their start time on, one that every process of the host reads alike. Only the
# hand-over is on it: every time iotest measures is on perf_counter(), which counts no time asleep (the kernel's
# clock does, on macOS) and has no steps. From Python 3.10 that is perf_counter() itself, one system-wide clock on
# Linux, macOS and Windows. Before 3.10, perf_counter() counted from the process's own first call on macOS and
# Windows (and monotonic() on macOS), so a spawned worker read its parent's start time as that parent's age ahead
# of it: there it is CLOCK_MONOTONIC, the kernel's (Linux, macOS, the BSDs). Not every build has it: Windows never
# does, nor python.org's macOS installers of 3.7 and 3.8 (built for macOS 10.9; bugs.python.org issue 39203). Then
# Windows's monotonic() (GetTickCount64, in 15.6 ms steps), and anywhere else the wall clock, which can step but
# is shared
if sys.version_info >= (3, 10):
	shared_clock = time.perf_counter
elif hasattr(time, 'clock_gettime') and hasattr(time, 'CLOCK_MONOTONIC'):
	shared_clock = functools.partial(time.clock_gettime, time.CLOCK_MONOTONIC)
elif sys.platform == 'win32':
	shared_clock = time.monotonic
else:
	shared_clock = time.time

def own_clock(shared_time):
	# a time on shared_clock(), moved onto this process's perf_counter()
	return time.perf_counter() + (shared_time - shared_clock())

def wait_for_barrier(start_time):
	# one long sleep until about 1 s before the barrier, then the 1 ms loop for the precise start
	ahead = start_time - time.perf_counter() - 1
	if ahead > 0:
		time.sleep(ahead)
	while time.perf_counter() < start_time:
		time.sleep(0.001)

# the verbose per-op line's word for each op
OP_VERBS = {'write': 'Wrote', 'read': 'Read', 'index': 'Indexed', 'create': 'Create', 'stat': 'Stat', 'unlink': 'Unlink'}

def worker(file_count, file_size, directory, mode, counter, quiet, zeros, thread_start_time, unique=False, progress_to_stderr=False, timeline=False, block_size=None, verify=False, simultaneous_run_id=None, process_count=0):
	# every timed pass's worker; with simultaneous_run_id, a simultaneous pass's writer or reader (mode write or
	# read) on its own files in that run's tree. The ops append to a list as they go; it becomes one compact
	# record after the last. Returns that record, by how much the worker started late (None on time) and with timeline
	# its OpTimeline record. thread_start_time, the pass's start, comes on shared_clock(): from here on it is on this
	# process's perf_counter(), like the ops
	thread_start_time = own_clock(thread_start_time)
	local_results = []
	local_kinds = [] if mode == 'random' else None
	# only with --timeline; without it the loop below does no timeline work beyond a None check
	local_timeline = OpTimeline(counter, thread_start_time) if timeline else None
	log = functools.partial(worker_color_log, int_to_color(os.getpid()), quiet=quiet)
	log(f'Worker {counter} scheduled to start at {thread_start_time-time.perf_counter():.4f} later in {mode} mode.')
	writes = mode in ('write', 'random', 'comprehensive')
	content = FileContent(file_size, zeros, unique, new_stamp_id(), block_size, verify, process_count)
	if writes:
		# make it now, before the start barrier, not in the timed window
		content.prepare()
	read_buffer = bytearray(block_size or file_size) if mode in ('read', 'random', 'comprehensive') else None
	is_meta = mode.startswith('meta_')
	if is_meta:
		work_dir = meta_dir_path(directory, counter)
		file_path = functools.partial(meta_file_path, directory, counter)
	else:
		work_dir, file_path = data_paths(directory, counter, mode, simultaneous_run_id)
	makes = writes or mode in ('index', 'meta_create')
	try:
		# a pass that only reads or removes opens it too: none works through a link that is refused
		folder = WorkFolder(directory, work_dir, make=makes)
	except FileNotFoundError:
		if makes:
			raise
		# each operation says that nothing is there
		folder = None
	if mode == 'meta_create':
		remove_meta_leftovers(folder)
	late = None
	if time.perf_counter() > thread_start_time:
		worker_log(f'Worker {counter} started late, expected start time {thread_start_time}, actual start time {time.perf_counter()}', level='error', quiet=quiet)
		late = time.perf_counter() - thread_start_time
	log(f'Worker {counter} primed, waiting for {thread_start_time-time.perf_counter():.4f} seconds.')
	# with -q (the default) the loop builds no per-op log line: that costs about as much as a fast metadata op,
	# inside the timed pass. Without it, log_op() prints the same line as always
	verbose = not quiet
	width = len(str(file_count))
	pid = os.getpid()

	def log_op(file_index, file_name, text):
		log(f"[Process {pid}]\tFile {str(file_index).zfill(width)}/{file_count}:\t{file_name}\t{text}")
	# simultaneous workers print no progress digits
	progress = quiet and simultaneous_run_id is None
	phase = mode[len('meta_'):] if is_meta else None
	# wait until thread_start_time
	wait_for_barrier(thread_start_time)
	reportInterval = max(file_count // 10,1)
	for i in range(file_count):
		# print a digit every 10% of the files
		if progress and i % reportInterval == 0:
				# stderr when stdout carries the JSON summary
				print(f'\r{i//reportInterval}',end='',flush=True,file=sys.stderr if progress_to_stderr else None)
		file_name = file_path(i, file_count)
		write_file = functools.partial(content.write, index=i, quiet=quiet, folder=folder) if writes else None
		file_index = i + 1
		attempt = time.perf_counter() if local_timeline is not None else None
		if mode == 'comprehensive':
			resultList = []
			moved_name = file_name + ".moved"
			op_result = write_file(file_name)
			if local_timeline is not None:
				local_timeline.add('write', file_index, attempt, op_result)
			resultList.append(op_time(op_result))
			attempt = time.perf_counter() if local_timeline is not None else None
			op_result = move_file(file_name, moved_name, quiet=quiet)
			if local_timeline is not None:
				local_timeline.add('move', file_index, attempt, op_result)
			resultList.append(op_time(op_result))
			attempt = time.perf_counter() if local_timeline is not None else None
			stat_result = stat_file(moved_name, quiet=quiet)
			if local_timeline is not None:
				local_timeline.add('stat', file_index, attempt, stat_result)
			size = stat_result[2]
			if size != file_size:
				worker_log(f"{LEVEL_COLORS['critical']}File {file_name} size is wrong, expected {file_size}, got {size}{COLOR_END}", level='error', quiet=quiet)
			resultList.append(op_time(stat_result))
			attempt = time.perf_counter() if local_timeline is not None else None
			op_result = read_file(moved_name, file_size, quiet, buffer=read_buffer, block_size=block_size, verify=verify)
			if local_timeline is not None:
				local_timeline.add('read', file_index, attempt, op_result)
			resultList.append(op_time(op_result))
			try:
				os.remove(moved_name)
			except OSError:
				pass
			if verbose:
				log_op(file_index, file_name, f'W: {format_op(resultList[0], ".4f")} M: {format_op(resultList[1], ".4f")} S: {format_op(resultList[2], ".4f")} R: {format_op(resultList[3], ".4f")}')
			local_results.extend(resultList)
			continue
		if mode == 'write' or (mode == 'random' and random.getrandbits(1)):
			op = 'write'
			op_result = write_file(file_name)
		elif mode in ('read', 'random'):
			op = 'read'
			op_result = read_file(file_name, file_size, quiet, buffer=read_buffer, block_size=block_size, verify=verify)
		elif mode == 'index':
			# This will test the indexing performance of the filesystem
			op = 'index'
			op_result = index_file(file_name, quiet)
		else:
			op = phase
			op_result = meta_file(phase, file_name, quiet)
		if local_timeline is not None:
			local_timeline.add(op, file_index, attempt, op_result)
		op_duration = op_time(op_result)
		local_results.append(op_duration)
		if local_kinds is not None:
			local_kinds.append(OP_CODES[op])
		if verbose:
			log_op(file_index, file_name, f"{OP_VERBS[op]}\t{format_op(op_duration)}")
	ended = time.perf_counter() - thread_start_time
	if folder is not None:
		folder.close()
	if mode == 'meta_unlink':
		remove_meta_dir(work_dir)
	log(f'Worker {counter} finished.')
	return (results_record(local_results, local_kinds, ended), late,
		None if local_timeline is None else local_timeline.record())

# worker directories are named by the counter at this width whatever the process count, so a run at another
# count uses the same workers' files: a smaller count is the first workers of a larger one
WORKER_NAME_DIGITS = 4

def worker_counter_name(counter):
	return str(counter).zfill(WORKER_NAME_DIGITS)

def worker_file_path(directory, counter_name, index, file_count):
	return os.path.join(directory, str(counter_name), f"temp_{str(index + 1).zfill(len(str(file_count)))}.bin")

def worker_dirs(directories, process_count):
	# (directory, counter_name) of every plain worker
	for counter in range(process_count):
		yield directories[counter % len(directories)], worker_counter_name(counter)

# what a file's size is rounded up to on the disk, by nearly every filesystem
DISK_BLOCK = 4096

def on_disk(size):
	return -(-size // DISK_BLOCK) * DISK_BLOCK

def scan_worker_files(directories, process_count, file_count, file_size):
	# the plain workers' temp files as the run finds them, one os.stat per file: per worker, in counter order,
	# (bytes its files take on the disk, how many of them are missing or not file_size bytes, how many are missing).
	# Names do not depend on the process count, so the first n entries describe a run at n workers
	scan = []
	for directory, counter_name in worker_dirs(directories, process_count):
		existing = wrong = missing = 0
		for index in range(file_count):
			size = existing_size(worker_file_path(directory, counter_name, index, file_count))
			existing += on_disk(size)
			wrong += size != file_size
			missing += not size
		scan.append((existing, wrong, missing))
	return scan

def written_by(directories, file_count, scan):
	# how many workers were given files where a run was short of its -pc: what the first tag of the last worker that has any says
	# (FileContent.write()); a later write of more would have written them too. 0 where it does not: as many as -pc asked for, files
	# of 3.75.0 and older, or without the tags of -u, or none
	last, path = 0, ''
	for number, ((directory, counter_name), (existing, _, _)) in enumerate(zip(worker_dirs(directories, len(scan)), scan), 1):
		if existing:
			last, path = number, worker_file_path(directory, counter_name, 0, file_count)
	if not existing_size(path):
		return 0
	try:
		with open(path, 'rb', buffering=0) as f:
			disable_os_cache(f.fileno())
			start = int.from_bytes(f.read(16), 'little')
	except OSError:
		return 0
	# file 0 in the lower half, then the count, then block 0
	count = start >> 32 if start < 2**64 and start % 2**32 == 0 else 0
	# a damaged one takes no file that is there out of the check, itself among them
	return count and max(count, last)

FREE_SPACE_MARGIN = 0.95

COPY_ON_WRITE_FILESYSTEMS = ('btrfs', 'zfs')

def is_on(directory, fstypes, mountinfo_lines):
	mount = find_mount(os.path.realpath(directory), mountinfo_lines)
	return mount is not None and mount.fstype in fstypes

def space_needed(modes, file_size, file_count, process_count, directories, writers, readers, mountinfo_lines, scan):
	# the most that each directory receives during the run: bytes, and files. scan: scan_worker_files() of at least
	# process_count workers, for the modes that keep their files; writers and readers: a simultaneous pass's workers by
	# their roles. needed assumes a rewrite frees the old file first; cow_extra is what copy-on-write
	# filesystems need on top when a snapshot keeps the old blocks allocated
	needed, cow_extra, files = (dict.fromkeys(directories, 0) for _ in range(3))
	cow = {d for d in directories if is_on(d, COPY_ON_WRITE_FILESYSTEMS, mountinfo_lines)}
	file_size = on_disk(file_size)
	for counter in range(process_count):
		directory = directories[counter % len(directories)]
		if any(mode in modes for mode in ('write', 'random', 'read')):
			existing, wrong, missing = scan[counter]
			files[directory] += missing
			if 'write' in modes or 'random' in modes:
				# larger files of an earlier run make no room for the other workers, which may come first
				needed[directory] += max(file_size * file_count - existing, 0)
				if directory in cow:
					cow_extra[directory] += existing
			else:
				# only the missing and wrong-size files are written
				needed[directory] += file_size * wrong
		if 'comprehensive' in modes:
			# it deletes each file after reading it
			needed[directory] += file_size
			files[directory] += 1
		if 'simultaneous' in modes:
			# the files to read are laid out first, then the writers' come beside them
			simultaneous_files = file_count * ((counter < writers) + (counter < readers))
			needed[directory] += file_size * simultaneous_files
			files[directory] += simultaneous_files
		if 'meta' in modes:
			# empty, and all there at once
			files[directory] += file_count
	return needed, cow_extra, files

def warn_few_inodes(files_by_dir, tl):
	# a filesystem can have space left, and no inodes: then nobody can make a file there. Only a warning, as some say what
	# they could make right now, not what they could make (and btrfs, which has no such limit, says 0 of 0)
	if not hasattr(os, 'statvfs'):
		return
	filesystems = {}
	for directory, files in files_by_dir.items():
		filesystems.setdefault(os.stat(directory).st_dev, []).append((directory, files))
	for group in filesystems.values():
		files = sum(count for _, count in group)
		state = os.statvfs(group[0][0])
		if state.f_files and files > state.f_favail:
			tl.teelog(f"Warning! This run makes {files} files in {', '.join(directory for directory, _ in group)}, where the filesystem "
				f"has inodes for {state.f_favail} more. Reduce -fc or -pc.", level='warning')

def space_pool(directory, mountinfo_lines):
	# directories drawing on the same free space; btrfs subvolumes and ZFS datasets
	# each get their own st_dev but share their filesystem's or pool's free space
	mount = find_mount(os.path.realpath(directory), mountinfo_lines)
	if mount:
		if mount.fstype == 'btrfs':
			return ('btrfs', mount.source)
		if mount.fstype == 'zfs':
			return ('zfs', mount.source.split('/')[0])
	return ('dev', os.stat(directory).st_dev)

def check_free_space(needed_by_dir, tl, mountinfo_lines, cow_extra):
	spare = f"keeping {100 - FREE_SPACE_MARGIN * 100:.0f}% spare"
	enough = True
	pools = {}
	for directory, needed in needed_by_dir.items():
		free = shutil.disk_usage(directory).free
		# each directory on its own: a ZFS quota or btrfs qgroup can leave it less room than its pool
		if needed > free * FREE_SPACE_MARGIN:
			tl.teeerror(f"Not enough free space for {directory}: this run needs {format_bytes(needed)}B, "
				f"{format_bytes(free)}B free ({spare}).")
			enough = False
		elif needed + cow_extra[directory] > free * FREE_SPACE_MARGIN:
			tl.teelog(f"Warning: {directory} is copy-on-write; rewriting the existing test files frees their "
				f"old blocks only if no snapshot holds them. If one does, this run needs up to "
				f"{format_bytes(needed + cow_extra[directory])}B ({format_bytes(free)}B free).", level='warning')
		pool = pools.setdefault(space_pool(directory, mountinfo_lines), [0, 0, [], 0])
		pool[0] += needed
		pool[1] = max(pool[1], free)
		pool[2].append(directory)
		pool[3] += cow_extra[directory]
	# ...and together, when several directories draw on one pool
	for needed, free, dirs, extra in pools.values():
		if len(dirs) < 2:
			continue
		if needed > free * FREE_SPACE_MARGIN:
			tl.teeerror(f"Not enough free space for {', '.join(dirs)}, which share their free space: "
				f"this run needs {format_bytes(needed)}B, {format_bytes(free)}B free ({spare}).")
			enough = False
		elif extra and needed + extra > free * FREE_SPACE_MARGIN:
			tl.teelog(f"Warning: {', '.join(dirs)} share copy-on-write free space; rewriting the existing "
				f"test files frees their old blocks only if no snapshot holds them. If one does, this run "
				f"needs up to {format_bytes(needed + extra)}B ({format_bytes(free)}B free).", level='warning')
	if not enough:
		tl.teeerror("Nothing was written. Reduce -fs, -fc or -pc (or use -ts) and try again.")
	return enough

# the most plain workers that the last run, or a tuning's runs, had (check_run()). Every run's workers are the first that
# many, so the leftover hint covers the files this run used, and not those of other runs' workers beyond them
largest_worker_run = 0

# the modes whose passes use the plain workers' temp files (index makes its folders next to them)
WORKER_FILE_MODES = ('write', 'read', 'random', 'comprehensive', 'index')

def run_file_names(folder, file_count):
	# what a plain worker's folder has of a run of file_count files: temp_<i>.bin, and the one that a stopped
	# comprehensive or index pass was at, temp_<i>.bin.moved or the folder temp_<i>.bin.index
	for name in folder.names():
		match = re.fullmatch(r'temp_([0-9]+)\.bin(\.moved|\.index)?', name)
		if match and len(match.group(1)) == len(str(file_count)) and 1 <= int(match.group(1)) <= file_count:
			yield name

def cleanup_worker_files(directories, process_count, file_count):
	# remove only the run's files, then their worker dirs if now empty
	for directory, counter_name in worker_dirs(directories, process_count):
		work_dir = os.path.join(directory, counter_name)
		try:
			with WorkFolder(directory, work_dir) as folder:
				for name in run_file_names(folder, file_count):
					folder.remove(name, os.rmdir if name.endswith('.index') else os.remove)
			os.rmdir(work_dir)
		except OSError:
			pass

def cleanup_meta_dirs(directories, process_count):
	for directory, counter_name in worker_dirs(directories, process_count):
		meta_dir = meta_dir_path(directory, counter_name)
		try:
			with WorkFolder(directory, meta_dir) as folder:
				remove_meta_leftovers(folder)
			remove_meta_dir(meta_dir)
		except OSError:
			pass
		try:
			os.rmdir(os.path.join(directory, counter_name))
		except OSError:
			pass

def leftover_hint(directories, worker_count, file_count):
	# the files of the first worker_count workers, a worker at a time instead of holding every path
	count = total = 0
	for directory, counter_name in worker_dirs(directories, worker_count):
		work_dir = os.path.join(directory, counter_name)
		try:
			with WorkFolder(directory, work_dir) as folder:
				for name in run_file_names(folder, file_count):
					try:
						st = os.stat(os.path.join(work_dir, name))
					except OSError:
						continue
					if stat.S_ISREG(st.st_mode):
						count += 1
						total += st.st_size
		except OSError:
			continue
	if not count:
		return None
	return (f"Left {count} test files ({format_bytes(total)}B) in {', '.join(directories)}; "
		"use -cl/--cleanup to remove them.")

SIMULTANEOUS_TREE = '.iotest_simul_'

def simultaneous_tree(base_directory, run_id):
	return os.path.join(base_directory, SIMULTANEOUS_TREE + run_id)

def simultaneous_worker_dir(base_directory, run_id, counter):
	return os.path.join(simultaneous_tree(base_directory, run_id), f"worker_{counter}")

def left_trees_hint(directories):
	# the trees of simultaneous runs that are in these directories after this run, which removes its own: folders named as
	# iotest names them, by the date and time of a run. Named, not removed: whether the run is over cannot be told from
	# here (it may be another host's)
	trees = []
	for directory in directories:
		try:
			names = os.listdir(directory)
		except OSError:
			continue
		trees.extend(os.path.join(directory, name) for name in sorted(names)
			if re.fullmatch(re.escape(SIMULTANEOUS_TREE) + '[0-9_-]+', name))
	if not trees:
		return None
	return f"Found the files of another simultaneous run: {', '.join(trees)}. Delete them, unless that run is still going."

def simultaneous_file_path(worker_dir, role, index, file_count):
	# a simultaneous writer's files are write_<i>.bin, the layout's and the readers' read_<i>.bin
	return os.path.join(worker_dir, f"{role}_{str(index + 1).zfill(len(str(file_count)))}.bin")

def data_paths(directory, counter, role, simultaneous_run_id=None):
	# a worker's directory, and file_path(index, file_count) of its data files: a plain worker's, or with
	# simultaneous_run_id those of its role in that run's tree
	if simultaneous_run_id is None:
		return os.path.join(directory, str(counter)), functools.partial(worker_file_path, directory, counter)
	work_dir = simultaneous_worker_dir(directory, simultaneous_run_id, counter)
	return work_dir, functools.partial(simultaneous_file_path, work_dir, role)

def layout_worker(file_count, file_size, directory, run_id, counter, quiet, zeros, unique=False, block_size=None, verify=False, process_count=0):
	# writes the files the next pass reads that are missing or of another size, before its clock starts, and leaves the
	# others as they are: a plain worker's, or with run_id a simultaneous run's read files. Returns an error text for each
	# that it could not write
	content = FileContent(file_size, zeros, unique, new_stamp_id(), block_size, verify, process_count)
	work_dir, file_path = data_paths(directory, counter, 'read', run_id)
	failures = []
	with WorkFolder(directory, work_dir, make=True) as folder:
		for i in range(file_count):
			file_name = file_path(i, file_count)
			if existing_size(file_name) == file_size:
				continue
			op_result = content.write(file_name, i, quiet=quiet, folder=folder)
			if op_result[0] is None:
				failures.append(str(op_result[1]))
	return failures

def cleanup_simultaneous_tree(directories, run_id):
	# the run's tree in each directory that has one
	for base in directories:
		shutil.rmtree(simultaneous_tree(base, run_id), ignore_errors=True)

def run_layout(file_count, file_size, directories, run_id, workers,
		quiet, zeros, tl, unique=False, block_size=None, verify=False, process_count=0):
	# writes what the next pass reads and does not find, untimed (layout_worker()), for these workers (their
	# numbers) of a run with process_count: the plain workers' files, or a simultaneous run's with its run_id. Returns an
	# error text per file that could not be written
	tl.teeprint(f"Layout pass, not timed: writing the files to read that are missing or of another size ({len(workers)} workers)...")
	layout_start = time.perf_counter()
	processes = [Process(target=layout_worker, args=(file_count, file_size, directories[counter % len(directories)], run_id,
		worker_counter_name(counter), quiet, zeros, unique, block_size, verify, process_count)) for counter in workers]
	run_processes(processes)
	# a worker that died (a MemoryError making its content, a directory it cannot create, ...) reported nothing, so all
	# its files count as failed
	failures = [error for p in processes for error in p.result or ()] + dead_worker_errors(processes, file_count)
	if failures:
		tl.teeerror(f"Layout pass could not write {len(failures)} read files, first error: {failures[0]}")
	tl.teeprint(f"Layout pass complete in {time.perf_counter() - layout_start:.4f} s")
	return failures

def normalize_directories(directory):
	if isinstance(directory, str):
		return [directory]
	if directory is None:
		return [os.getcwd()]
	return list(directory)

class RunOptions:
	# every option of one invocation; a new option is added here, with its default
	def __init__(self, *, file_size, file_count, process_count, modes, directories=None,
			quiet=True, zeros=False, stealth=False, message_end_point_address=None, no_report=False,
			threshold_to_report_anomaly=0, benchmark_time=5, unique=False, cleanup=False, json_path=None, start_at=None,
			block_size=None, verify=False, timeline=False):
		self.file_size = file_size
		self.file_count = file_count
		self.process_count = process_count
		self.modes = modes
		self.directories = normalize_directories(directories)
		self.quiet = quiet
		self.zeros = zeros
		self.stealth = stealth
		self.message_end_point_address = message_end_point_address
		self.no_report = no_report
		self.threshold_to_report_anomaly = threshold_to_report_anomaly
		self.benchmark_time = benchmark_time
		# --verify implies -u: unstamped blocks repeat (across a worker's files, and within a file
		# with -bs or -z), so the CRC could not tell a block written to the wrong place from the right one
		self.unique = unique or verify
		self.verify = verify
		self.cleanup = cleanup
		self.json_path = json_path
		self.start_at = start_at
		# as requested; run_iotest() treats one at least the file size as unset
		self.block_size = block_size
		# write <base>_ops.csv, also with no_report
		self.timeline = timeline

	def replace(self, **changes):
		values = dict(vars(self))
		values.update(changes)
		return RunOptions(**values)


# This code adds a key to a dictionary, 
# but if the key already exists, 
# it adds a suffix to the key and tries to add it again. 
# If that key already exists, it adds another suffix and tries again, 
# until it finds a key that doesn't already exist, 
# and adds the key and value pair to the dictionary.

def addToDicWithoutOverwrite(dic,key,value):
	if key in dic:
		dic[f'{key}_1'] = dic.pop(key)
	if f'{key}_1' in dic:
		i = 2
		while f'{key}_{i}' in dic:
			i += 1
		dic[f'{key}_{i}'] = value
	else:
		dic[key] = value

def add_key(keys, key, samples, process_count, total_time=None, late=(), estimated=False, planned_ops=None, working=None):
	# one result key of a pass, as one record: its op times and failed ops (a failed op carries its error text
	# instead of a duration, see op_time), the pass's wall time, the workers that ran it and how late they started.
	# planned_ops: the files of a failed layout pass; working: how many of the workers came back. A repeated key is
	# renamed (write_1, write_2, ...) with all its figures; returns the record
	times, failed = [], []
	for sample in samples:
		(failed if isinstance(sample, str) else times).append(sample)
	record = {'times': times, 'failed': failed, 'total_time': total_time, 'process_count': process_count,
		'late': (len(late), max(late) if late else 0.0), 'estimated': estimated, 'planned_ops': planned_ops, 'working': working}
	addToDicWithoutOverwrite(keys, key, record)
	return record

def warn_late_starts(tl, mode, late, process_count):
	if late:
		tl.teelog(f"{len(late)} of {process_count} workers started late in {mode} mode, up to {max(late):.4f} s late; sync figures include the delay.", level='warning')

def start_and_join(processes):
	# POSIX multiprocessing flushes stdout before starting a child, Windows does not: without this, piped
	# output there shows the workers' lines ahead of what this process printed before starting them
	sys.stdout.flush()
	sys.stderr.flush()
	for p in processes:
		start_process(p)
	for p in processes:
		# in turn: one that is done before its turn waits with its result, which no figure counts
		p.finish()

def run_processes(processes):
	# runs a pass's processes to their end. When the run is stopped before that (Ctrl+C, a signal, an error), they are
	# ended first, so nothing writes any more when its files are cleaned up. The loops are in functions of their own: from
	# Python 3.12 a Ctrl+C at the jump back of a loop directly in the try passes the finally (cpython issue 139622)
	try:
		start_and_join(processes)
	finally:
		end_processes(processes)

def dead_worker_errors(processes, file_count):
	# a worker hands its results over only at the very end, so one that dies
	# (e.g. it cannot create its directory) loses every op it was given
	errors = []
	for p in processes:
		if p.result is None:
			errors.extend([f"worker process exited with code {p.exitcode} before reporting results"] * file_count)
	return errors

def unchecked_files(scan, process_count, file_count, written):
	# an error text for each file of the workers that check_run() had no room for, where an earlier run has left some, or has
	# written some (written_by()): a --verify that has not read them does not know whether they are whole
	errors = []
	for counter, (existing, _, _) in enumerate(scan):
		if counter >= process_count and (existing or counter < written):
			errors.extend([f"not checked: no room for the process that reads the files of {worker_counter_name(counter)}"] * file_count)
	return errors

def total_failed_ops(result):
	# layout write failures are failed ops too, under their layout key
	return sum(len(errors) for errors in result.get('failedOps', {}).values())

def benchmarkGenSpeed(file_size, file_count,zeros,timeout=5):
	# the bytes per second that this process generates
	start_time = time.perf_counter()
	c = 0
	while True:
		if zeros:
			content = b'\x00' * file_size
		else:
			content = almost_urandom(file_size)
		# free it now, or the next iteration holds two buffers while generating
		del content
		c += 1
		if (file_count > 0 and c >= file_count) or time.perf_counter() - start_time > timeout:
			break
	genTime = time.perf_counter() - start_time
	genSize = file_size * c
	return genSize / genTime

# The generation benchmark times making file content; a worker's read buffer is timed here. bytearray()
# zero-fills it (about 0.15 s/GiB on one core), so one sample allocation of up to this size gives the rate
ALLOC_SAMPLE_BYTES = 64 * 2**20
# workers allocate their read buffers at the same time and share the memory bandwidth: assume that together they
# go at most this many times as fast as one alone (3-5x measured with 4 to 16 workers on a 32-thread machine),
# with a margin for the noise of one sample
ALLOC_PARALLEL_SPEEDUP = 2
ALLOC_MARGIN = 1.5

def measure_alloc_speed(buffer_size):
	# bytes per second this process allocates a zero-filled bytearray at, from one of at most ALLOC_SAMPLE_BYTES
	sample = min(buffer_size, ALLOC_SAMPLE_BYTES)
	start = time.perf_counter()
	buf = bytearray(sample)
	elapsed = time.perf_counter() - start
	del buf
	return sample / elapsed if elapsed > 0 else None

def read_buffer_workers(modes, process_count, simultaneous_readers):
	# how many workers of one pass allocate a read buffer before its start barrier, the most of any pass
	if any(mode in ('read', 'random', 'comprehensive') for mode in modes):
		return process_count
	return simultaneous_readers if 'simultaneous' in modes else 0

def read_buffer_alloc_time(buffer_size, workers, alloc_speed):
	# seconds until the last of the workers has its read buffer, from the rate one alone allocates at
	if not workers or not alloc_speed:
		return 0.0
	return buffer_size * workers / (alloc_speed * min(workers, ALLOC_PARALLEL_SPEEDUP)) * ALLOC_MARGIN

def process_start_delay(process_count, gen_time=0.0, alloc_time=0.0):
	# from scheduling a pass to its start barrier: the processes start, then each worker makes its file
	# content and allocates its read buffer
	return 0.005 * process_count + 1 + gen_time + alloc_time

TUNING_TOLERANCE = 1.10
MAX_TUNING_ATTEMPTS = 20
SIMULTANEOUS_TUNING_BENCHMARK_TIME = 1

def supports_write_throughput_tuning(modes):
	return 'write' in modes or 'comprehensive' in modes or 'simultaneous' in modes

def supports_read_throughput_tuning(modes):
	return 'read' in modes or 'comprehensive' in modes or 'simultaneous' in modes

def sync_bandwidth_bps(outResults, totalTime, file_size, file_count, process_count, mode, mode_process_counts=None):
	if mode not in outResults or mode not in totalTime or totalTime[mode] <= 0:
		return None
	effective_pc = (mode_process_counts or {}).get(mode, process_count)
	total_size = file_size * file_count * effective_pc
	return total_size / totalTime[mode]

def measure_role_bandwidth(result, role):
	# of the role's first pass: the keys of several are write_1, write_2, ...
	key = role if role in result['outResults'] else f'{role}_1'
	return sync_bandwidth_bps(
		result['outResults'], result['totalTime'],
		result['file_size'], result['file_count'],
		result['process_count'], key,
		result.get('mode_process_counts'))

def calc_iops(op_times, total_time, process_count):
	# call: ops per second of per-process time spent inside the op calls
	# sync: ops per second of wall-clock time for the whole pass
	op_count = len(op_times)
	total_p_time = sum(op_times) / process_count if process_count > 0 else 0
	call_iops = op_count / total_p_time if total_p_time > 0 else None
	sync_iops = op_count / total_time if total_time and total_time > 0 else None
	return call_iops, sync_iops

def format_iops(iops):
	if iops is None:
		return 'N/A'
	return f"{iops:,.2f}"

SHORT_REPORT_TIMEOUT = 10

def post_short_report(message_end_point_address, content):
	payload = json.dumps({'content': content}).encode()
	# an explicit agent: some webhook hosts (Discord) reject urllib's default Python-urllib one
	request = urllib.request.Request(message_end_point_address, data=payload, method='POST',
		headers={'Content-Type': 'application/json', 'User-Agent': f'iotest/{version}'})
	with urllib.request.urlopen(request, timeout=SHORT_REPORT_TIMEOUT):
		pass

def full_address(address):
	# curl assumed http:// for a bare host:port/path; keep accepting those
	return address if '://' in address else 'http://' + address

def address_host(address):
	# what the log and the messages name of an -addr: its host and port, never the rest of it
	try:
		return urllib.parse.urlsplit(full_address(address)).netloc.rpartition('@')[2] or 'the -addr address'
	except ValueError:
		return 'the -addr address'

def send_short_reports(message_end_point_address, short_reports, tl):
	# a notification failure must not cost the results, so this runs after the report is out
	for sent, short_report in enumerate(short_reports):
		try:
			post_short_report(full_address(message_end_point_address), short_report)
		except Exception as e:
			# the rest would most likely fail the same way, each after a full timeout
			skipped = len(short_reports) - sent - 1
			skipped_note = f" (skipping {skipped} more)" if skipped else ""
			# the network's and the server's errors are OSErrors; the others are about the address, and quote it
			reason = e if isinstance(e, OSError) else f"{type(e).__name__}, is the address right?"
			tl.teeerror(f"Failed to send short report to {address_host(message_end_point_address)}: {reason}{skipped_note}")
			return

# data buffers a worker holds in a pass of each mode, as (file content, read buffers): its file content (writers,
# and the generation benchmark's processes), its read buffer (readers), or both. A simultaneous worker writes or
# reads, and counts as a writer: file content is never smaller than a read buffer. Index and meta passes move no
# data. layout is the pass that writes what a read pass would not find
BUFFER_COPIES = {'write': (1, 0), 'read': (0, 1), 'random': (1, 1), 'comprehensive': (1, 1), 'simultaneous': (1, 0),
	'benchmark': (1, 0), 'index': (0, 0), 'meta': (0, 0), 'layout': (1, 0)}

def buffer_memory(modes, buffer_size, read_size):
	# the most a worker's data buffers take at once, in any of its passes, with file content of buffer_size and
	# read buffers of read_size (with sizes of 1, how many it holds)
	return max((contents * buffer_size + reads * read_size for contents, reads in map(BUFFER_COPIES.get, modes)), default=0)

# ops each process performs per file in each mode (meta is three passes of one op)
OPS_PER_FILE = {'write': 1, 'read': 1, 'random': 1, 'index': 1, 'comprehensive': 4, 'meta': 3, 'simultaneous': 1}

# memory per op performed, by mode, in the parent. Every run keeps each op's result until it ends: workers hand a
# pass's over as compact records (8 bytes an op), and the parent keeps them as the float lists of the result dict
# (about 32 bytes an op). --timeline adds the op's record: 21 bytes in arrays, plus the copy made handing it over.
# Measured as the slope of its peak RSS from -fc 10000 to 30000 at -pc 4 with files of 1 byte (Python 3.11, Linux,
# fork, 2 runs per mode, 2026-12-27). Results: 45 to 67 bytes an op, simultaneous 107 to 111 (listing its tree to
# delete it counts in). The timeline: 18 to 41 more. Each figure is the largest slope plus about 20 %, rounded up to
# 10; write, read and index, which return the same one float per op, share the largest of theirs.
# These cover the parent only: each worker's own memory for its pass (its result list, and with --timeline the
# timeline arrays) is not counted separately, since it peaks before the parent decodes that pass, and the ~20 %
# margin covers it; account for it before tightening these. Failed ops' error texts (100-200 bytes each) are not
# counted.
RESULT_BYTES_PER_OP = {'write': 90, 'read': 90, 'index': 90, 'simultaneous': 140, 'comprehensive': 70,
	'random': 70, 'meta': 60}
TIMELINE_BYTES_PER_OP = {'write': 50, 'read': 50, 'index': 50, 'simultaneous': 50, 'comprehensive': 30,
	'random': 50, 'meta': 40}

def worker_memory():
	# what a worker takes beside its test data. Forked from this process, or from Python's fork server, which has loaded
	# iotest too, it shares most of its memory; spawned (macOS, Windows) it is a Python of its own. What a container's memory
	# grew by, a worker, with 36 and 100 of them (Python 3.12 with numpy, and 3.14; 2026-12-27): 3.1 to 5.1 MiB, or 14 to
	# 20.5 MiB; and it takes up to 3.5 MiB to generate its data (GEN_CHUNK)
	return (24 if multiprocessing.get_start_method() == 'spawn' else 8) * 2**20

def shared_memory():
	# what a run takes once, whatever its number of workers: this process grows, and Python's fork server (the default on
	# Linux from 3.14 on) is a process with iotest loaded, beside a helper. By how much a container's memory grew with 2 to 16
	# workers, less what grew with their number (Python 3.6 to 3.14, 2026-12-28): 1 to 11 MiB forked, 12 spawned, 25 to 32 with
	# the fork server, 38 with numpy
	return {'forkserver': 40, 'spawn': 12}.get(multiprocessing.get_start_method(), 8) * 2**20

# the data buffers are counted a fifth larger than they are, so that a run which just fits leaves the others some memory
MEMORY_MARGIN = 1.2

# so much of the files being written waits in memory for the disk at the most, where limit_kills_writers(): in containers of
# 500 MB to 4 GB, 4 to 12 dd of 3.6 to 5 GB together were killed below 1.5 GB and not from there on (Linux 7.0 and 7.3,
# disks of 0.1 to 2 GB/s, 2026-12-28)
MOST_UNWRITTEN = 1500 * 10**6

def limit_kills_writers():
	# whether Linux, at a control group's limit, kills a process sooner than it waits until the disk has what was written,
	# which it cannot drop before. It does with its multi-generational LRU, which some distributions turn on: a container of
	# 100 MB lost a single dd of 200 MB (Linux 7.0). On 6.12 processes were killed with it, on XFS and ext4, and not without it
	try:
		with open('/sys/kernel/mm/lru_gen/enabled') as f:
			return bool(int(f.read(), 16) & 1)
	except (OSError, ValueError):
		return False

def memory_per_process(modes, buffer_size, file_count, timeline=False, read_size=None, margin=MEMORY_MARGIN):
	# a worker by itself and its data buffers (file content of buffer_size, read buffers of read_size, by default the same),
	# plus what the parent keeps for every op it performs over the run
	op_bytes = sum(OPS_PER_FILE.get(mode, 0) * (RESULT_BYTES_PER_OP.get(mode, 0)
		+ (TIMELINE_BYTES_PER_OP.get(mode, 0) if timeline else 0)) for mode in modes)
	read_size = buffer_size if read_size is None else read_size
	return worker_memory() + buffer_memory(modes, buffer_size, read_size) * margin + file_count * op_bytes

# seconds the run waits after warning that it may push the system into swap, to read the warning and press Ctrl+C:
# what the warning has said since it came in (2025-02), and the README too (the sleep was 16 s until 3.72.0)
MEMORY_WARNING_PAUSE = 15

def mac_free_memory(vm_stat):
	# from what macOS's vm_stat prints: the free pages, those that hold files and those that their programs let go of, which
	# is what its Activity Monitor does not count as used
	page_size = int(re.search(r'page size of (\d+) bytes', vm_stat).group(1))
	return page_size * sum(map(int, re.findall(r'^(?:Pages free|Pages purgeable|File-backed pages):\s+(\d+)', vm_stat, re.MULTILINE)))

def in_lxc():
	# whether /proc/meminfo is an LXC container's own (lxcfs is mounted on it): what its limit leaves, which its control groups may
	# not show (Proxmox sets it one above them). ZFS's figures are the whole host's there
	return os.path.ismount('/proc/meminfo')

def in_user_namespace():
	# as in an unprivileged LXC container, and in Docker inside one: there /proc/meminfo is the whole host's, and nothing shows the limit
	# around it
	try:
		with open('/proc/self/uid_map') as f:
			return f.read().split() != ['0', '0', str(2**32 - 1)]
	except OSError:
		return False

def zfs_cache():
	# what ZFS gives back of its own cache (the ARC) when others need memory: all but its smallest size. Linux counts it as used.
	# With 3.1 GiB of 3.8 in it, 55 runs that took nearly all of that lost no process (ZFS 2.1, Linux 6.1, 2026-12-28)
	try:
		with open('/proc/spl/kstat/zfs/arcstats') as f:
			sizes = {name: value for name, *_, value in map(str.split, f)}
		return max(int(sizes['size']) - int(sizes['c_min']), 0)
	except (OSError, ValueError, KeyError):
		return 0

def read_meminfo():
	# (memory, swap) in bytes that this host has left; (math.inf, 0) where it does not say (Windows)
	try:
		if sys.platform == 'darwin':
			# no swap: macOS makes its swap files as it needs them, until the disk is full. Counting on that brought a Mac down
			vm_stat = subprocess.run(['vm_stat'], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, universal_newlines=True, timeout=5)
			return mac_free_memory(vm_stat.stdout), 0
		with open('/proc/meminfo') as f:
			sizes = {name: int(size.split()[0]) * 1024 for name, _, size in (line.partition(':') for line in f)}
		return sizes['MemAvailable'] + (0 if in_lxc() or in_user_namespace() else zfs_cache()), sizes['SwapFree']
	except (OSError, subprocess.SubprocessError, AttributeError, KeyError):
		return math.inf, 0

def whole_memory():
	# all the memory that this machine has, whoever uses it now; math.inf where it does not say (Windows)
	if 'SC_PHYS_PAGES' not in getattr(os, 'sysconf_names', {}):
		return math.inf
	return os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES')

def memory_cgroups(mountinfo_lines):
	# the folders of the control groups whose limits hold for this process, its own and those above it: a container's, a
	# batch job's. With cgroup v2, or v1's memory controller (CentOS 7)
	paths = {}
	try:
		with open('/proc/self/cgroup') as f:
			for line in f:
				_, controllers, path = line.rstrip('\n').split(':', 2)
				if not controllers or 'memory' in controllers.split(','):
					paths['cgroup' if controllers else 'cgroup2'] = path
	except OSError:
		return
	for mount in parse_mounts(mountinfo_lines):
		if mount.fstype not in paths or (mount.fstype == 'cgroup' and 'memory' not in mount.options):
			continue
		# a container can see its own group as the top one
		below = os.path.relpath(paths[mount.fstype], mount.root)
		folder = mount.point if below.startswith('..') else os.path.normpath(os.path.join(mount.point, below))
		while True:
			yield folder
			if folder == mount.point:
				break
			folder = os.path.dirname(folder)

def cgroup_left(folder, limit, used, cache=0):
	# what a control group leaves of one of its limits; math.inf without that limit: no such file (the other version's, or
	# no swap accounting), or "max" in it
	numbers = []
	for name in (limit, used):
		try:
			with open(os.path.join(folder, name)) as f:
				numbers.append(int(f.read()))
		except (OSError, ValueError):
			return math.inf
	return max(numbers[0] - numbers[1] + cache, 0)

def available_memory(mountinfo_lines):
	# (memory, swap, limited) for this run: the bytes that the host has left, or those that a control group leaves of its
	# limit where they are fewer, and whether they are
	memory, swap = read_meminfo()
	limited = in_lxc()
	for folder in memory_cgroups(mountinfo_lines):
		try:
			with open(os.path.join(folder, 'memory.stat')) as f:
				stats = dict(line.split() for line in f)
		except OSError:
			continue
		left = functools.partial(cgroup_left, folder)
		# the group's file cache is as good as free: the kernel drops it first; so are the inodes of files that were used (2 KiB
		# each: 200 MiB after a run of 100,000), which v1 does not name. v1 has the groups below it in total_ alone
		cache = sum(int(stats.get('total_' + name, stats.get(name, 0))) for name in ('inactive_file', 'active_file', 'slab_reclaimable'))
		# v2 (above memory.high it slows a process down until it stands still), then v1
		group = min(left('memory.max', 'memory.current', cache), left('memory.high', 'memory.current', cache),
			left('memory.limit_in_bytes', 'memory.usage_in_bytes', cache))
		if group < memory:
			memory, limited = group, True
		# v2 limits the swap by itself, v1 memory and swap together
		swap = min(swap, left('memory.swap.max', 'memory.swap.current'),
			max(left('memory.memsw.limit_in_bytes', 'memory.memsw.usage_in_bytes', cache) - memory, 0))
	return memory, swap, limited

NETWORK_FILESYSTEMS = ('nfs', 'nfs4', 'cifs', 'smb3')
# their files are in memory (rootfs: a node without a disk)
MEMORY_FILESYSTEMS = ('tmpfs', 'ramfs', 'rootfs')

def read_mountinfo():
	try:
		with open('/proc/self/mountinfo') as f:
			return f.read().splitlines()
	except OSError:
		return []

def unescape_mount_path(path):
	# mountinfo writes space, tab, newline and backslash as octal escapes (\040 ...)
	return re.sub(r'\\([0-7]{3})', lambda m: chr(int(m.group(1), 8)), path)

Mount = collections.namedtuple('Mount', 'point root fstype source options')

def parse_mounts(mountinfo_lines):
	for line in mountinfo_lines:
		fields = line.split()
		if '-' not in fields:
			continue
		sep = fields.index('-')
		if sep < 5 or len(fields) < sep + 3:
			continue
		# the last field has the filesystem's own options
		yield Mount(unescape_mount_path(fields[4]), unescape_mount_path(fields[3]), fields[sep + 1],
			unescape_mount_path(fields[sep + 2]), fields[-1].split(','))

def find_mount(path, mountinfo_lines):
	# the deepest mount whose mount point contains path
	best = None
	for mount in parse_mounts(mountinfo_lines):
		inside = path == mount.point or path.startswith(mount.point.rstrip('/') + '/')
		# >= so a later line for the same mount point (mounted on top) wins
		if inside and (best is None or len(mount.point) >= len(best.point)):
			best = mount
	return best

def zfs_dedup_property(dataset):
	try:
		proc = subprocess.run(['zfs', 'get', '-H', '-o', 'value', 'dedup', dataset],
			stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, universal_newlines=True, timeout=5)
	except Exception:
		return None
	if proc.returncode != 0:
		return None
	return proc.stdout.strip() or None

def dedup_warning(directory, mountinfo_lines):
	mount = find_mount(os.path.realpath(directory), mountinfo_lines)
	if not mount:
		return None
	fstype, source = mount.fstype, mount.source
	if fstype in NETWORK_FILESYSTEMS:
		reason = f"is on {fstype} ({source}), which may deduplicate on the server"
	elif fstype == 'zfs':
		dedup = zfs_dedup_property(source)
		if not dedup or dedup == 'off':
			return None
		reason = f"is on ZFS dataset {source} with dedup={dedup}"
	else:
		return None
	return (f"Warning! {directory} {reason}. Each worker writes identical files, "
		"so results may be optimistic. Use -u/--unique_files to make every file unique.")

def memory_warning(directory, mountinfo_lines):
	# for every pass: what is written there does not reach a disk
	mount = find_mount(os.path.realpath(directory), mountinfo_lines)
	if mount and mount.fstype in MEMORY_FILESYSTEMS:
		reason = f"is on {mount.fstype}, which keeps its files in memory"
	elif mount and mount.fstype == 'overlay' and not {'volatile', 'fsync=volatile'}.isdisjoint(mount.options):
		# the root of some containers
		reason = "is on an overlay mounted volatile, where fsync does nothing"
	else:
		return None
	return f"Warning! {directory} {reason}: the figures are those of memory. To measure the disks, give a directory on them (-d)."

def cache_warning(directory, mountinfo_lines):
	# for passes that read: a cache that iotest cannot drop
	mount = find_mount(os.path.realpath(directory), mountinfo_lines)
	if not mount:
		return None
	fstype, source = mount.fstype, mount.source
	if fstype in NETWORK_FILESYSTEMS:
		reason = f"is on {fstype} ({source}), whose server can answer reads from its memory"
	elif fstype == 'zfs':
		# the ARC: posix_fadvise(DONTNEED) does not reach it, in OpenZFS 2.4 neither (dmu_evict_range() evicts from the dbuf cache)
		reason = f"is on ZFS ({source}), which can answer reads from its own cache in memory"
	elif fstype.startswith('fuse'):
		# the pages iotest drops are those of the FUSE file; mergerfs's own reads leave the real file's in memory (all
		# 20 MiB of one were still there after the drop, 2026-12-24)
		reason = f"is on {fstype} ({source}), whose own program can answer reads from memory"
	else:
		return None
	return f"Warning! {directory} {reason}. To measure the disks, read more than that memory holds (-ts)."

REPORT_SUFFIXES = ('.csv', '_report.txt', '_ops.csv')

def report_base_name(modes, directories, file_size, file_count, process_count, current_date_time):
	dir_str_repr = "_".join([d.replace('/','-').replace('\\','-').replace(':','-').replace('--','-').replace(' ','_') for d in directories])
	head = f"iotest_{'-'.join(modes)}_"
	tail = f"_fs={file_size}_fc={file_count}_pc={process_count}_{current_date_time}"
	# file names are limited to 255 bytes, so only the directory part may shrink. Bytes as the OS gets them:
	# os.fsencode() also takes the undecodable bytes of a directory name (surrogate escapes, -d $'/scratch/\xff')
	room = 255 - max(len(os.fsencode(suffix)) for suffix in REPORT_SUFFIXES) - len(os.fsencode(head + tail))
	if len(os.fsencode(dir_str_repr)) > room:
		marker = '~' + hashlib.sha1(os.fsencode(dir_str_repr)).hexdigest()[:8]
		room -= len(marker)
		# whole characters only, so an escaped byte or a multi-byte character is never cut in half
		kept = []
		for char in dir_str_repr:
			room -= len(os.fsencode(char))
			if room < 0:
				break
			kept.append(char)
		dir_str_repr = ''.join(kept) + marker
	return head + dir_str_repr + tail

def timeline_ops(record):
	# one worker's ops of one pass, in the order it ran them, so by start: (start, op, worker, file_index, duration, error)
	counter, ops, file_indexes, starts, durations, errors = record
	file_indexes = memoryview(file_indexes).cast('I')
	starts = memoryview(starts).cast('d')
	durations = memoryview(durations).cast('d')
	for position, start in enumerate(starts):
		failed = position in errors
		yield (start, OP_NAMES[ops[position]], counter, file_indexes[position],
			None if failed else durations[position], errors[position] if failed else '')

def write_timeline(timeline_passes):
	def write(f):
		writer = csv.writer(f)
		writer.writerow(['pass', 'mode', 'op', 'worker', 'file_index', 'start_s', 'duration_s', 'error'])
		# passes are already in order. Within one, each worker's ops are in start order, so a lazy merge
		# orders them with one pending row per worker; equal starts keep the order the records arrived in
		for pass_index, mode, records in timeline_passes:
			for start, op, counter, file_index, duration, error in heapq.merge(*map(timeline_ops, records), key=lambda row: row[0]):
				writer.writerow([pass_index, mode, op, counter, file_index, '%.6f' % start,
					'' if duration is None else '%.6f' % duration, error])
	return write

def write_report_file(path, write_content, tl, report_errors, newline=None, opener=None):
	# the files in -d are made new (own_file_opener()); --json's PATH is the user's, and opened as it is
	try:
		# csv writes its own line endings, so it needs newline='' to avoid \r\r\n on Windows. An error text can carry
		# the undecodable bytes of a directory name (-d $'/scratch/\xff', surrogate escapes), which strict UTF-8
		# would refuse, losing the file: they are written as \udcff, as the JSON's escapes write them
		with open(path, "w", newline=newline, encoding="utf-8", errors="backslashreplace", opener=opener) as f:
			write_content(f)
	except (OSError, ValueError) as e:
		message = f"Could not write {path}: {e}"
		tl.teeerror(message)
		report_errors.append(message)
		return False
	return True

def summarize_key(times, failed, effective_pc, total_time, file_size, has_bytes, working=None):
	# raw numbers for one result key; the text report and the JSON are both built from this. working: how many of the
	# effective_pc workers came back with results, all of them by default: the call figures are of those
	stats = {'ops': len(times), 'failed': len(failed), 'first_error': str(failed[0]) if failed else None,
		'process_count': effective_pc, 'total_bytes': file_size * len(times) if has_bytes else None,
		'bytes_per_s_call': None, 'bytes_per_s_sync': None, 'io_time_pct': None,
		'iops_call': None, 'iops_sync': None, 'latency_s': None}
	if not times:
		return stats
	# a sorted copy: the CSV keeps the arrival order
	times = sorted(times)
	count = len(times)
	stats['latency_s'] = {'avg': sum(times) / count, 'median': times[count // 2], 'p1': times[int(count * 0.01)],
		'p99': times[int(count * 0.99)], 'p99_9': times[int(count * 0.999)], 'max': times[-1]}
	stats['iops_call'], stats['iops_sync'] = calc_iops(times, total_time, working or effective_pc)
	if has_bytes:
		total_p_time = sum(times) / (working or effective_pc)
		if total_p_time > 0:
			stats['bytes_per_s_call'] = stats['total_bytes'] / total_p_time
		if total_time and total_time > 0:
			stats['bytes_per_s_sync'] = stats['total_bytes'] / total_time
			stats['io_time_pct'] = total_p_time / total_time * 100
	return stats

def format_key_report(mode, stats, late, estimated, zeros, storage_notes, planned_ops=None):
	# planned_ops: the files of a failed layout pass, whose writes are not timed
	report = ["*"*80, f"Report for {mode} mode:"]
	# these warnings are about timed results, which a layout section has none of
	if planned_ops is None:
		if zeros:
			report.append("Warning! Using zeros for file content. Compressed filesystems will show optimistic results.")
		report.extend(storage_notes)
	op_count = stats['ops'] + stats['failed'] if planned_ops is None else planned_ops
	if stats['failed']:
		report.append(f"Failed {mode} ops:      \t{stats['failed']} of {op_count}, first error: {stats['first_error']}")
	if late[0]:
		report.append(f"Late starts:           \t{late[0]} of {stats['process_count']} workers, up to {late[1]:.4f} s late (sync figures include the delay)")
	latency = stats['latency_s']
	if latency is None:
		if planned_ops is None:
			report.append(f"No successful {mode} ops, skipping timing statistics.")
		else:
			report.append("Layout writes are not timed, and the timed pass that reads these files did not run.")
		report.append("-"*80)
		return report
	if stats['total_bytes'] is not None:
		call_bps = stats['bytes_per_s_call']
		sync_bps = stats['bytes_per_s_sync']
		pct = stats['io_time_pct']
		report.append(f"Total {mode} size:      \t{format_bytes(stats['total_bytes'])}B")
		report.append(f"{mode} bandwidth (call):\t{format_bytes(call_bps)}B/s" if call_bps is not None else f"{mode} bandwidth (call):\tN/A")
		if call_bps is not None:
			report.append(f"                       \t{format_bytes(call_bps * 8,use_1024_bytes=False)}bps")
		report.append(f"{mode} bandwidth (sync):\t{format_bytes(sync_bps)}B/s" if sync_bps is not None else f"{mode} bandwidth (sync):\tN/A")
		if sync_bps is not None:
			report.append(f"                       \t{format_bytes(sync_bps * 8,use_1024_bytes=False)}bps")
		report.append(f"IO time % (IO wait):   \t{pct:.2f}%" if pct is not None else "IO time % (IO wait):   \tN/A")
	report.append(f"Total {mode} ops:       \t{stats['ops']}")
	report.append(f"{mode} IOPS (call):     \t{format_iops(stats['iops_call'])}")
	report.append(f"{mode} IOPS (sync):     \t{format_iops(stats['iops_sync'])}")
	report.append(f"Average {mode} time:    \t{latency['avg']:.4f} s")
	report.append(f"Median {mode} time:     \t{latency['median']:.4f} s")
	report.append(f"1 % low {mode} time:    \t{latency['p1']:.4f} s")
	report.append(f"1 % high {mode} time:   \t{latency['p99']:.4f} s")
	report.append(f"0.1 % high {mode} time: \t{latency['p99_9']:.4f} s")
	report.append(f"Highest {mode} time:    \t{latency['max']:.4f} s")
	if estimated:
		report.append("Note: sync figures are estimates: comprehensive mode splits the pass time across write/move/stat/read by their share of op time.")
	report.append("-"*80)
	return report

def build_json_summary(options, started, key_stats, keys, report_errors, start_late=()):
	results = {}
	for key, stats in key_stats.items():
		entry = dict(stats)
		entry['sync_estimated'] = keys[key]['estimated']
		late_n, late_max = keys[key]['late']
		entry['late_workers'] = late_n
		entry['max_late_s'] = late_max
		results[key] = entry
	return {
		'tool': 'iotest',
		'version': version,
		'host': socket.gethostname(),
		'started': started,
		'options': {'file_size': int(options.file_size), 'file_count': options.file_count,
			'process_count': options.process_count, 'directories': options.directories,
			'modes': options.modes, 'zeros': options.zeros, 'unique': options.unique,
			'start_at': options.start_at,
			'block_size': None if options.block_size is None else int(options.block_size),
			'verify': options.verify, 'timeline': options.timeline},
		# how long the synchronized first pass started after --start_at; null without it, and when no pass ran to
		# start then (a failed layout skips its pass, a benchmark-only run has none), not "on time"
		'start_late_s': start_late[0] if start_late else None,
		'results': results,
		'failed_ops': sum(stats['failed'] for stats in key_stats.values()),
		'report_errors': list(report_errors),
	}

def write_json_summary(path, summary, tl, report_errors):
	# ensure_ascii (the default) escapes every non-ASCII character, an undecodable one too: valid JSON, all ASCII
	text = json.dumps(summary, indent=2) + '\n'
	if path == '-':
		sys.stdout.write(text)
		sys.stdout.flush()
	elif write_report_file(path, lambda f: f.write(text), tl, report_errors):
		tl.teeprint(f"JSON written to {path}")

def first_pass_start(start_at, process_start_delay, tl, start_notes, start_late):
	# the synchronized pass waits for start_at; if too little time is left for the
	# workers to prime, it starts after the usual delay instead and says how late. On shared_clock(), like every
	# pass's start
	now = shared_clock()
	remaining = start_at - time.time()
	start_notes.append(f"Synchronized start at {datetime.datetime.fromtimestamp(start_at).astimezone().isoformat(timespec='seconds')} (--start_at)")
	if remaining >= process_start_delay:
		start_late.append(0.0)
		tl.teeprint(f"Waiting until {datetime.datetime.fromtimestamp(start_at).astimezone().isoformat(timespec='seconds')} for --start_at ({remaining:.1f} s)")
		return now + remaining
	late_by = process_start_delay - remaining
	start_late.append(late_by)
	start_notes.append(f"Started {late_by:.1f} s late: less than the {process_start_delay:.1f} s process start delay was left")
	tl.teelog(f"Warning | iotest: --start_at is too soon; the first pass starts {late_by:.1f} s late", level='warning')
	return now + process_start_delay

def main(file_size, file_count, process_count, directory,modes,quiet,zeros,tl=None,stealth=False,message_end_point_address=None,no_report=False,threshold_to_report_anomaly = 0,benchmarkTime = 5,tuning_attempt=False,simultaneous_write_count=None,simultaneous_run_id=None,simultaneous_skip_layout=False,simultaneous_skip_cleanup=False,simultaneous_layout_workers=None,simultaneous_layout_process_count=None,unique=False,cleanup=False,json_path=None,start_at=None,block_size=None,verify=False,timeline=False):
	# the original entry point, kept for callers that pass options one by one. simultaneous_layout_workers and
	# simultaneous_layout_process_count are accepted and ignored: the layout is for the workers that read it, and worker
	# names no longer depend on the process count
	options = RunOptions(file_size=file_size, file_count=file_count, process_count=process_count,
		modes=modes, directories=directory, quiet=quiet, zeros=zeros, stealth=stealth,
		message_end_point_address=message_end_point_address, no_report=no_report,
		threshold_to_report_anomaly=threshold_to_report_anomaly, benchmark_time=benchmarkTime,
		unique=unique, cleanup=cleanup, json_path=json_path, start_at=start_at, block_size=block_size,
		verify=verify, timeline=timeline)
	return run_iotest(options, tl=tl, tuning_attempt=tuning_attempt,
		simultaneous_write_count=simultaneous_write_count, simultaneous_run_id=simultaneous_run_id,
		simultaneous_skip_layout=simultaneous_skip_layout, simultaneous_skip_cleanup=simultaneous_skip_cleanup)

def cleanup_run(options, process_count):
	# only after passes that use the temp files: a meta run has nothing but its own directories
	if any(mode in WORKER_FILE_MODES for mode in options.modes):
		cleanup_worker_files(options.directories, process_count, options.file_count)
	if 'meta' in options.modes:
		cleanup_meta_dirs(options.directories, process_count)

def simultaneous_split(process_count, write_count=None):
	# (writers, readers) of a simultaneous pass: half and half, or write_count writers, but at least one of each
	writers = process_count // 2 if write_count is None else max(min(write_count, process_count - 1), 1)
	return writers, process_count - writers

def scan_run_files(options):
	# scan_worker_files() for the modes that keep their files
	if not any(mode in ('write', 'random', 'read') for mode in options.modes):
		return []
	return scan_worker_files(options.directories, options.process_count, options.file_count, int(options.file_size))

def verifies_first(options):
	# --verify asks whether the files an earlier run wrote are still there and whole: until a pass of this run has written
	# them, a read reports one that is not, and nothing is written in its place (nor is room or memory for it needed)
	return options.verify and next((mode for mode in options.modes if mode in ('write', 'read', 'random', 'comprehensive')), None) == 'read'

def check_run(options, tl, scan, write_count=None, tuning=False):
	# everything that is looked at before anything is written, once for a run or for a tuning with all its runs, whose
	# process counts only go down from here: what can make the figures too good, and whether the memory and the disks have
	# what it takes. Returns the process count that there is memory for, and what to say in the reports: (in each, in those
	# of reads). Exits when the run cannot fit. scan: scan_run_files(options)
	global largest_worker_run
	modes, directories, process_count = options.modes, options.directories, options.process_count
	file_size, file_count = int(options.file_size), options.file_count
	new = {directory for directory in directories if not os.path.isdir(directory)}
	for directory in directories:
		os.makedirs(directory, exist_ok=True)
		# autofs mounts what belongs there when somebody looks into it
		os.path.exists(os.path.join(directory, '.'))
	mountinfo = read_mountinfo()
	for directory in directories:
		mount = find_mount(os.path.realpath(directory), mountinfo)
		# a share that is not mounted shows here: its directory is on the disk below, or was not there at all
		where = [f"is on {mount.point} ({mount.fstype}, {mount.source})"] if mount else []
		if directory in new:
			where.append("was not there: iotest has made it")
		if where:
			tl.teeprint(f"{directory} {' and '.join(where)}")
	notes = [], []
	if modes != ['benchmark']:
		notes[0].extend(filter(None, (memory_warning(d, mountinfo) for d in directories)))
	# index and benchmark write no file data, so dedup cannot skew them
	if not options.unique and any(mode not in ('index', 'benchmark', 'meta') for mode in modes):
		notes[0].extend(filter(None, (dedup_warning(d, mountinfo) for d in directories)))
	if any(mode in ('read', 'random', 'comprehensive', 'simultaneous') for mode in modes):
		notes[1].extend(filter(None, (cache_warning(d, mountinfo) for d in directories)))
	for note in itertools.chain(*notes):
		tl.teelog(note, level='warning')

	checks = verifies_first(options)
	if checks:
		scan = [(existing, 0, 0) for existing, _, _ in scan]
	block_size = effective_block_size(options.block_size, file_size)
	worker_needs = functools.partial(memory_per_process, buffer_size=content_size(file_size, block_size), file_count=file_count,
		timeline=options.timeline, read_size=block_size or file_size)
	in_memory = [d for d in dict.fromkeys(directories) if is_on(d, MEMORY_FILESYSTEMS, mountinfo)]

	def split(count):
		# while a tuning looks for the split, all but one can be of either role
		return (count - 1, count - 1) if tuning else simultaneous_split(count, write_count)

	def space(count):
		return space_needed(modes, file_size, file_count, count, directories, *split(count), mountinfo, scan)

	def laying_out(count):
		# a layout pass has only the workers whose files are not there
		return sum(1 for _, wrong, _ in scan[:count] if wrong)

	def workers_need(count, margin=MEMORY_MARGIN):
		# by the pass that takes the most
		return max(count * worker_needs(modes, margin=margin), laying_out(count) * worker_needs([*modes, 'layout'], margin=margin))

	def files_in_memory(count):
		needed = space(count)[0] if in_memory else {}
		return sum(needed[d] for d in in_memory)

	def unwritten(count):
		# what waits for the disk when all that write at a time do (each syncs a file before its next one)
		writers = count if any(mode in ('write', 'random', 'comprehensive') for mode in modes) else max(laying_out(count),
			*(split(count) if 'simultaneous' in modes else (0,)))
		return min(writers * file_size, MOST_UNWRITTEN)

	def memory_needed(count):
		needed = workers_need(count)
		if waits_in_group:
			# in the place of the margin
			needed = max(needed, workers_need(count, margin=1) + unwritten(count))
		# what a run takes once, but not for a --verify: with one process fewer than in 3.75.0 it would pass over the last of its
		# files, which do not say how many there were (written_by()). 51 such reads by 11 processes in a container of 400 MB lost
		# none (Python 3.14, 2026-12-28)
		return (0 if checks else shared_memory()) + needed + files_in_memory(count)

	memory, swap, limited = available_memory(mountinfo)
	# simultaneous mode keeps a writer and a reader
	fewest = 2 if 'simultaneous' in modes else 1
	# the files that wait for the disk count against a group's limit, but not those that never do, nor ZFS's
	waits_in_group = limited and limit_kills_writers() and not all(is_on(d, (*MEMORY_FILESYSTEMS, 'zfs'), mountinfo) for d in directories)
	if waits_in_group and memory_needed(fewest) > memory + swap:
		# fewer processes do not help then: a single writer was killed as often as three or four
		waits_in_group = False
		# said only where the files are what does not fit: without them the run does
		if memory_needed(fewest) <= memory + swap:
			tl.teeerror("The files to write do not fit into the memory limit of this container or batch job, and this Linux may kill a process "
				"(exit code -9) sooner than it waits for the disk. Give a higher limit or a smaller -fs.")
	of_what = ' (what the memory limit of this container or batch job leaves)' if limited else ''
	if memory_needed(process_count) > memory + swap:
		tl.teeerror("Estimated total memory usage is more than the all available memory to use.")
		tl.teeerror(f"Physical available memory: {format_bytes(memory)}B{of_what}")
		tl.teeerror(f"Swap available memory: {format_bytes(swap)}B")
		with_files = ' (the files being written count under this limit)' if waits_in_group and unwritten(process_count) else ''
		tl.teeerror(f"Estimated total memory usage: {format_bytes(memory_needed(process_count))}B{with_files}")
		# refused is only what cannot go well: what is in use now may make room (macOS swaps), but not beyond the whole machine, or
		# a limit. Nor for test files that stay in memory: they are no process's, so the OOM killer would end others for them
		files = files_in_memory(fewest)
		if workers_need(fewest, margin=1) + files > (memory if limited or files else whole_memory()) + swap:
			room = 'what that limit leaves' if limited else 'the memory that is left' if files else 'all the memory of this machine'
			tl.teeerror(f"Not even {fewest} process{'es' if fewest > 1 else ''}{', whose test files stay in memory,' if files else ''} "
				f"would fit into {room}. Nothing was written. " + (
				"Reduce -fs or -fc." if files else
				"Reduce -fs or -fc, or give -bs (such as -bs 1m), with which a process holds far less than a file."
				if block_size is None else "Reduce -bs or -fc."))
			sys.exit(1)
		# as many as fit: a smaller count runs the same first workers, on the same files
		fitting_count = next((count for count in range(process_count, fewest, -1) if memory_needed(count) <= memory + swap), fewest)
		# the fewest a mode can run with may be the count it already has
		if fitting_count < process_count:
			process_count = fitting_count
			tl.teeerror(f"Reducing the number of processes to {process_count}")
	# one that ran out of open files halfway through starting its workers ended in tracebacks, multiprocessing's own among them
	fitting_count = allow_open_files(process_count)
	if fitting_count < process_count:
		if fitting_count < fewest:
			tl.teeerror(f"The limit on open files (ulimit -n) has no room for {fewest} process{'es' if fewest > 1 else ''}. "
				"Nothing was written. Raise the hard limit (ulimit -Hn).")
			sys.exit(1)
		tl.teeerror(f"The limit on open files (ulimit -n) has room for {fitting_count} processes, not {process_count}: reducing the "
			f"number of processes to {fitting_count}. Raise the hard limit (ulimit -Hn) for more.")
		process_count = fitting_count
	# the disk check needs the final process_count, but runs before the memory pause
	needed, cow_extra, files = space(process_count)
	warn_few_inodes(files, tl)
	if not check_free_space(needed, tl, mountinfo, cow_extra):
		sys.exit(1)
	if memory_needed(process_count) > memory * 0.9:
		tl.teeerror("Estimated total memory usage is more than 90% of the total non swap available memory.")
		tl.teeerror("You may want to reduce the file size or the number of processes.")
		tl.teeerror(f"Available memory: {format_bytes(memory)}B{of_what}")
		tl.teeerror(f"Estimated total memory usage: {format_bytes(memory_needed(process_count))}B")
		tl.teelog("If continuing, iotest will likely put very heavy pressure on swap memory and may lead to system crash.",level='critical')
		tl.teelog(f"Exit now (press Ctrl+C) or iotest will continue anyway in {MEMORY_WARNING_PAUSE} seconds...",level='critical')
		time.sleep(MEMORY_WARNING_PAUSE)
		tl.teelog("Warning! Continuing anyway... ",level='warning')
	# not before the pause: a run that is stopped there has written nothing, and the files are an earlier run's
	largest_worker_run = process_count if any(mode in WORKER_FILE_MODES for mode in modes) else 0
	return process_count, notes

def run_iotest(options, tl=None, tuning_attempt=False, notes=None, simultaneous_write_count=None, simultaneous_layout_workers=None, **settings):
	# one run (run_passes() names the settings). notes: check_run()'s, when a tuning has asked it for all its runs. With
	# -cl the run's test files are deleted however it ends: done, failed or stopped, but not when a check refused it, before
	# anything was written. simultaneous_layout_workers is accepted and ignored, as in main()
	if options.stealth:
		options = options.replace(quiet=True, no_report=True)
	if not tl:
		tl = Tee_Logger.teeLogger(suppressPrintout=options.quiet)
	if not options.directories:
		raise ValueError("At least one output directory must be provided")
	# before any pass runs; the command refuses it as an invalid argument
	if 'simultaneous' in options.modes and options.process_count < 2:
		raise ValueError("simultaneous mode requires process_count >= 2")
	# one os.stat per temp file, for the checks and for what has to be laid out before a pass reads it
	scan = scan_run_files(options)
	process_count = options.process_count
	if notes is None:
		process_count, notes = check_run(options, tl, scan, simultaneous_write_count)
	try:
		return run_passes(options, tl, process_count, notes, scan, tuning_attempt,
			simultaneous_split(process_count, simultaneous_write_count), **settings)
	finally:
		if options.cleanup:
			to_the_end(cleanup_run, options, process_count)

def run_passes(options, tl, process_count, notes, scan, tuning_attempt, simultaneous_roles, simultaneous_run_id=None,
		simultaneous_skip_layout=False, simultaneous_skip_cleanup=False):
	# read before the tuning override below: attempts must keep the digits off the JSON's stdout too
	json_to_stdout = options.json_path == '-'
	if tuning_attempt:
		# an attempt only feeds the tuner: no report files, no short reports, no timeline, and check_run() has shown its notes
		options = options.replace(no_report=True, message_end_point_address=None, json_path=None, timeline=False)
		notes = [], []
	started = datetime.datetime.now().astimezone().isoformat(timespec='seconds')
	file_size = int(options.file_size)
	modes = options.modes
	file_count = 0 if modes == ['benchmark'] else options.file_count
	quiet = options.quiet
	zeros = options.zeros
	unique = options.unique
	verify = options.verify
	directories = options.directories
	block_size = effective_block_size(options.block_size, file_size)
	# what each worker holds: file content to write, the whole file or with -bs its chunk pool, and a read
	# buffer, the whole file or one block
	buffer_size = content_size(file_size, block_size)
	read_size = block_size or file_size
	write_count, read_count = simultaneous_roles
	# result key -> its record (add_key())
	keys = {}
	start_notes = []
	start_late = []
	# the workers whose files a pass that reads would not find, kept up as the passes write and delete them
	missing = [counter for counter, (_, wrong, _) in enumerate(scan[:process_count]) if wrong]
	checking = verifies_first(options)
	# what the tags of the files written now say: how many workers have files then, or 0, as until 3.75.0, where that is all of -pc.
	# An earlier run's beyond this one's stay, and a later --verify is to miss them if they are lost
	with_files = max([process_count] + [number for number, (existing, _, _) in enumerate(scan, 1) if existing])
	with_files = with_files if with_files < options.process_count else 0
	# a --verify looks for no files that the run which wrote had no process for
	written = written_by(directories, file_count, scan) if checking else 0
	checked = min(process_count, written or process_count)
	if checking and checked < options.process_count:
		why = f"the run that wrote them had {written}" if checked == written else "there is no room for more"
		tl.teeerror(f"--verify looks for the files of {checked} of {options.process_count} processes: {why}.")
	# (pass, mode, its workers' records) of each pass; None each without --timeline
	timeline_passes = []
	pass_index = 0
	gen_benchmark_workers = write_count if 'simultaneous' in modes else process_count
	# measured before the generation benchmark's processes compete for memory bandwidth
	alloc_workers = read_buffer_workers(modes, process_count, read_count)
	alloc_time = read_buffer_alloc_time(read_size, alloc_workers, measure_alloc_speed(read_size)) if alloc_workers else 0.0
	benchmarked = False
	if all(mode in ('read', 'index', 'meta') for mode in modes):
		# it estimates how long workers take to generate data before the start barrier
		genTimeCalc = 0
		if 'meta' in modes:
			tl.teeprint("Skipping file generation benchmark (read, index and meta workers generate no data up front)")
		else:
			tl.teeprint("Skipping file generation benchmark (read and index workers generate no data up front)")
	else:
		benchmarked = True
		if zeros:
			generator = 'zeros'
		elif numpy_available:
			generator = 'numpy SFC64'
		else:
			generator = 'random.getrandbits'
		# workers generate only the buffer they hold
		buffer_kind = 'chunk pools' if block_size else 'files'
		tl.teeprint(f"Benchmarking file generation performance... using {gen_benchmark_workers}x {generator} with {format_bytes(buffer_size)}B {buffer_kind} * {file_count or 'unlimited'} for {options.benchmark_time}s")
		processes = [Process(target=benchmarkGenSpeed, args=(buffer_size, file_count, zeros, options.benchmark_time))
			for _ in range(gen_benchmark_workers)]
		genStartTime = time.perf_counter()
		run_processes(processes)
		genTime = time.perf_counter() - genStartTime
		genSpeed = sum(p.result or 0 for p in processes)
		# each holds two open files for as long as it is there (allow_open_files() counts those of one pass)
		processes.clear()
		if genSpeed > 0:
			genTimeCalc = buffer_size * gen_benchmark_workers / genSpeed
		else:
			genTimeCalc = 0
			tl.teeerror("File generation benchmark returned zero speed; using minimal process start delay")
		tl.teeprint(f"Generation speed:      \t{format_bytes(genSpeed)}B/s")
		tl.teeprint(f"                       \t{format_bytes(genSpeed * 8,use_1024_bytes=False)}b/s")
		tl.teeprint(f"Generation test time:  \t{genTime:.4f} s")
		tl.teeprint(f"Gen time calculated:   \t{genTimeCalc:.4f} s")
	processStartDelay = process_start_delay(process_count, genTimeCalc, alloc_time)
	if alloc_workers:
		tl.teeprint(f"Read buffer alloc time:\t{alloc_time:.4f} s")
	if benchmarked or alloc_workers:
		tl.teeprint(f"Process start delay:   \t{processStartDelay:.4f} s")
	sync_start_at = options.start_at
	# a meta run is three passes with their own barriers
	pass_modes = []
	for mode in modes:
		pass_modes.extend(['meta_' + phase for phase in META_PHASES] if mode == 'meta' else [mode])
	def lay_out(run_id, workers):
		# before a pass that reads: False, with the failures under a key of their own (layout_1, layout_2, ... when
		# several fail), when a file it reads could not be written. The report, the JSON and the report files show
		# them, the run exits 1, and the pass is skipped. The layout's writes are not timed: it has no times
		# Beside files with such tags these get them and a checksum too, or a later --verify calls them damaged
		tagged = run_id is None and written_by(directories, file_count, scan) > 0
		failures = run_layout(file_count, file_size, directories, run_id, workers, quiet, zeros, tl, unique or tagged,
			block_size, verify or tagged, with_files)
		if failures:
			add_key(keys, 'layout', failures, len(workers), planned_ops=file_count * len(workers))
		return not failures
	def run_pass(mode, roles, run_id=None):
		# one timed pass, whose workers all start together. roles: {what they do: how many of them}, the first workers of
		# each: tuning attempts at smaller counts overwrite the same writer files and read the layout's files, which the
		# tuner lays out for its largest process count. Returns for each role its results records, an error text for each
		# op of the workers that died, and by how much those that started late were late
		nonlocal sync_start_at
		if sync_start_at is not None:
			thread_start_time = first_pass_start(sync_start_at, processStartDelay, tl, start_notes, start_late)
			sync_start_at = None
		else:
			thread_start_time = shared_clock() + processStartDelay
		processes = {role: [Process(target=worker, args=(file_count, file_size, directories[counter % len(directories)], role,
			worker_counter_name(counter), quiet, zeros, thread_start_time, unique, json_to_stdout, options.timeline, block_size,
			verify, run_id, with_files)) for counter in range(count)] for role, count in roles.items()}
		run_processes(list(itertools.chain(*processes.values())))
		came_back = {}
		all_late, timelines = [], []
		for role, workers in processes.items():
			results = [p.result for p in workers if p.result is not None]
			late = [seconds for _, seconds, _ in results if seconds is not None]
			came_back[role] = [record for record, _, _ in results], dead_worker_errors(workers, file_count), late
			all_late += late
			timelines += [timeline for _, _, timeline in results]
		timeline_passes.append((pass_index, 'meta' if mode.startswith('meta_') else mode, timelines))
		warn_late_starts(tl, mode, all_late, sum(roles.values()))
		return came_back
	for mode in pass_modes:
		if mode == 'benchmark':
			continue
		pass_index += 1
		if mode in ('write', 'random', 'comprehensive'):
			checking = False
		if mode == 'random' or (mode == 'read' and not checking):
			if missing and not lay_out(None, missing):
				continue
			missing = []
		elif mode == 'write':
			missing = []
		elif mode == 'comprehensive':
			# it renames and deletes every file
			missing = list(range(process_count))
		if mode == 'simultaneous':
			run_id = simultaneous_run_id or tl.currentDateTime
			try:
				if not simultaneous_skip_layout and not lay_out(run_id, range(read_count)):
					# the finally below still cleans the tree up
					continue
				tl.teeprint(f"Simultaneous mode: {write_count} writers + {read_count} readers...")
				roles = {'write': write_count, 'read': read_count}
				for role, (results, dead_errors, late) in run_pass(mode, roles, run_id).items():
					add_key(keys, role, itertools.chain(result_samples(results), dead_errors), roles[role], pass_time(results), late, working=len(results))
			finally:
				if not simultaneous_skip_cleanup:
					to_the_end(cleanup_simultaneous_tree, directories, run_id)
					tl.teeprint("Simultaneous mode: cleaned up temporary files.")
			continue
		workers = checked if mode == 'read' and checking else process_count
		results, dead_errors, late = run_pass(mode, {mode: workers})[mode]
		total_time = pass_time(results)
		if mode == 'comprehensive':
			# a worker's record holds each file's write, move, stat and read in turn
			records = [add_key(keys, key, itertools.chain(result_samples(results, every=4, offset=offset), dead_errors),
				process_count, late=late, estimated=True, working=len(results)) for offset, key in enumerate(('write', 'move', 'stat', 'read'))]
			# the pass's wall time, split across the four by their share of op time
			sums = [sum(record['times']) for record in records]
			for record, part in zip(records, sums):
				record['total_time'] = total_time * (part / sum(sums)) if sum(sums) > 0 else total_time
		elif mode == 'random':
			# each op's kind is in its worker's record; dead workers never reported, so their kind is unknown
			for kind in ('write', 'read'):
				if any(OP_CODES[kind] in kinds for _, kinds, _, _ in results):
					add_key(keys, 'random_' + kind, result_samples(results, kind=OP_CODES[kind]), process_count, total_time, late, working=len(results))
			if dead_errors:
				add_key(keys, 'random', dead_errors, process_count, total_time, late)
		else:
			if mode == 'read' and checking:
				dead_errors += unchecked_files(scan, process_count, file_count, written)
			add_key(keys, mode, itertools.chain(result_samples(results), dead_errors), workers, total_time, late, working=len(results))
	report_errors = []
	writes_reports = not options.no_report and bool(keys)
	# an explicit --timeline is written also with -nr (and -S), like --json
	writes_timeline = options.timeline and bool(keys)
	if writes_reports or writes_timeline:
		report_base = os.path.join(directories[0], report_base_name(modes, directories, file_size, file_count, process_count, tl.currentDateTime))
	new_file = functools.partial(own_file_opener, None)
	report = list(start_notes)
	short_reports = []
	threshold_to_report_anomaly = options.threshold_to_report_anomaly
	key_stats = {}
	for mode, record in keys.items():
		stats = summarize_key(record['times'], record['failed'], record['process_count'], record['total_time'], file_size, 'write' in mode or 'read' in mode,
			record['working'])
		key_stats[mode] = stats
		failed = record['failed']
		planned_ops = record['planned_ops']
		op_count = stats['ops'] + stats['failed'] if planned_ops is None else planned_ops
		failed_note = f", {stats['failed']} of {op_count} ops failed" if failed else ''
		if failed and options.stealth and planned_ops is None:
			# -S does not show the report (a failed layout pass has said so already)
			tl.teeerror(f"Failed {mode} ops: {stats['failed']} of {op_count}, first error: {stats['first_error']}")
		storage_notes = notes[0] + (notes[1] if 'read' in mode else [])
		report.extend(format_key_report(mode, stats, record['late'], record['estimated'], zeros, storage_notes, planned_ops))
		if not record['times']:
			if options.message_end_point_address and failed:
				failed_text = f"all {op_count}" if stats['failed'] == op_count else f"{stats['failed']} of {op_count}"
				short_reports.append(f"Short Report for {mode} mode: {failed_text} ops failed, first error: {failed[0]}")
			continue
		latency = stats['latency_s']
		if threshold_to_report_anomaly and threshold_to_report_anomaly > 0 and latency['p99'] > (latency['p1'] * threshold_to_report_anomaly):
			report.append("Warning | iotest: 1% high is too high compared to 1% low!")
			report.append(f"Warning | iotest: 1% high is {latency['p99']:.4f} s, 1% low is {latency['p1']:.4f} s, threshold is {threshold_to_report_anomaly}")
		if options.message_end_point_address:
			if stats['total_bytes'] is not None:
				short_report = f"Short Report for {mode} mode: Speed {format_bytes(stats['bytes_per_s_call'])}B/s, {format_iops(stats['iops_call'])} IOPS @ {stats['io_time_pct']:.2f}% IO time"
			else:
				short_report = f"Short Report for {mode} mode: {format_iops(stats['iops_call'])} IOPS, avg {latency['avg']:.4f} s, median {latency['median']:.4f} s"
			short_reports.append(short_report + failed_note)
	# the text report goes first, so a failing result file cannot lose it
	# the workers' progress digits end without a newline: end their line on the stream they went to,
	# not inside the report, which the logger may prefix ("[INFO] ") on the digits' line
	if quiet:
		print(file=sys.stderr if json_to_stdout else None)
	tl.teeprint('\n'.join(report))
	if writes_reports:
		csv_file_name = report_base + REPORT_SUFFIXES[0]
		def write_csv(f):
			# the headers are just the keys in the dic, the values are the list of results
			f.write(','.join([key+'_time' for key in keys]) + '\n')
			# columns can differ in length (uneven simultaneous splits, failed ops), so pad short ones with blank cells
			for row in itertools.zip_longest(*(record['times'] for record in keys.values()), fillvalue=''):
				f.write(','.join(map(str,row)) + '\n')
		if write_report_file(csv_file_name, write_csv, tl, report_errors, opener=new_file):
			tl.teeprint(f"\nResults written to {csv_file_name}")
		report_file_name = report_base + REPORT_SUFFIXES[1]
		if write_report_file(report_file_name, lambda f: f.write('\n'.join(report)), tl, report_errors, opener=new_file):
			tl.teeprint(f"Report written to {report_file_name}")
	if writes_timeline:
		ops_file_name = report_base + REPORT_SUFFIXES[2]
		if write_report_file(ops_file_name, write_timeline(timeline_passes), tl, report_errors, newline='', opener=new_file):
			tl.teeprint(f"Timeline written to {ops_file_name}")
	if writes_reports:
		print(f"Log file: {tl.logFileName}")
	if options.json_path:
		write_json_summary(options.json_path, build_json_summary(options, started, key_stats, keys, report_errors, start_late), tl, report_errors)
	if options.message_end_point_address and short_reports:
		send_short_reports(options.message_end_point_address, short_reports, tl)
	def by_key(field):
		return {key: record[field] for key, record in keys.items() if record[field] is not None}
	return {
		'outResults': by_key('times'),
		'totalTime': by_key('total_time'),
		'process_count': process_count,
		'file_size': file_size,
		'file_count': file_count,
		'mode_process_counts': by_key('process_count'),
		'failedOps': by_key('failed'),
		'late_starts': by_key('late'),
		'sync_estimated': by_key('estimated'),
		'report_errors': report_errors,
	}

MODE_ALIASES = {
	'r': ['read'],
	'w': ['write'],
	'rw': ['write', 'read'],
	'wr': ['write', 'read'],
	'i': ['index'],
	'm': ['meta'],
	'rwi': ['write', 'read', 'index'],
	'wri': ['write', 'read', 'index'],
	'c': ['comprehensive'],
	'b': ['benchmark'],
	'read': ['read'],
	'write': ['write'],
	'random': ['random'],
	'index': ['index'],
	'meta': ['meta'],
	'comprehensive': ['comprehensive'],
	'benchmark': ['benchmark'],
	's': ['simultaneous'],
	'simultaneous': ['simultaneous'],
}

def parse_modes(mode_args):
	if isinstance(mode_args, str):
		mode_args = [mode_args]
	modes = []
	for token in mode_args:
		key = token.lower()
		if key in MODE_ALIASES:
			modes.extend(MODE_ALIASES[key])
	return modes

def _run_tuning_main(options, tl, process_count, simultaneous_write_count=None, session=None):
	# tuning_attempt=True: no report files and no short reports. session: what every run of the tuning is given
	result = run_iotest(options.replace(process_count=process_count), tl=tl, tuning_attempt=True,
		simultaneous_write_count=simultaneous_write_count, **(session or {}))
	failed = total_failed_ops(result)
	if failed:
		tl.teeerror(f"Tuning attempt had {failed} failed ops; not tuning against incomplete results.")
		sys.exit(1)
	return result

def _finalize_tuning_run(options, tl, process_count, simultaneous_write_count=None, session=None):
	if not options.no_report or options.message_end_point_address or options.json_path or options.timeline:
		result = run_iotest(options.replace(process_count=process_count), tl=tl,
			simultaneous_write_count=simultaneous_write_count, **(session or {}))
		if total_failed_ops(result) or result['report_errors']:
			sys.exit(1)

def format_throughput(measured, targets):
	return ' '.join(f"{role}={format_bytes(bps)}B/s" + (f" (target {format_bytes(targets[role])}B/s)" if role in targets else '')
		for role, bps in measured.items())

def measure_roles(result, roles, tl):
	measured = {role: measure_role_bandwidth(result, role) for role in roles}
	if None in measured.values():
		tl.teeerror(f"Cannot measure sync bandwidth for {'/'.join(roles)}")
		sys.exit(1)
	return measured

def fewest_workers(run, counts, most):
	# every tuner's search: the setting with the fewest workers that reached every target (None when none did), and
	# whether it is within TUNING_TOLERANCE of them. counts: {role: workers} to start with (one entry for roles that
	# share their workers); most: how many there are together. run(attempt, counts) runs one attempt and returns how many
	# times its target each reached, and the setting to return for it. The next attempt goes where that points: in
	# proportion, rounded up, since a worker too few misses the target, but with every target reached at least halfway down
	# to the most workers that missed: storage that a few workers fill is no slower with fewer, and in proportion the count
	# would crawl down to them or stop above. The search ends close to the targets, when it points to counts already tried,
	# or at the attempt limit
	tried, missed, best, fewest, close = [], {}, None, None, False
	for attempt in range(1, MAX_TUNING_ATTEMPTS + 1):
		reached, setting = run(attempt, counts)
		tried.append(counts)
		total = sum(counts.values())
		met = min(reached.values()) >= 1
		if met and (fewest is None or total <= fewest):
			best, fewest, close = setting, total, max(reached.values()) <= TUNING_TOLERANCE
			if close:
				break
		following = {}
		for role, count in counts.items():
			wanted = math.ceil(count / reached[role])
			if reached[role] < 1:
				missed[role] = count
			elif met:
				low = missed.get(role, 0)
				if low >= count:
					# a miss with more workers than now says nothing (noise, or the other role had more too)
					low = 0
				wanted = max(min(wanted, (low + count) // 2), low + 1)
			following[role] = wanted
		counts = following
		if sum(counts.values()) > most:
			# more than there are: all there are, between two roles in the ratio they asked for
			shares = estimate_simultaneous_split(most, *counts.values()) if len(counts) == 2 else (most,)
			counts = dict(zip(counts, shares))
		if counts in tried:
			break
	return best, close

def accept_tuning(tl, setting, close, measured, targets):
	verdict = 'Target throughput reached' if close else 'Above target with the fewest workers that reached it; accepting as best effort'
	tl.teeprint(f"{verdict}: {setting}, {format_throughput(measured, targets)}")

def give_up_tuning(tl, process_count):
	tl.teeerror(f"No attempt reached the target throughput, with process_count={process_count} at most. Not increasing process_count.")
	sys.exit(1)

def tune_process_count(options, tl, targets, session):
	# plain passes: every role runs with the one process count
	most = options.process_count
	tl.teeprint(f"Target throughput tuning: {format_throughput(targets, {})}, starting process_count={most}")
	def run(attempt, counts):
		process_count = counts['processes']
		measured = measure_roles(_run_tuning_main(options, tl, process_count, session=session), targets, tl)
		tl.teeprint(f"tpt attempt {attempt}: pc={process_count} {format_throughput(measured, targets)}")
		return {'processes': min(measured[role] / target for role, target in targets.items())}, (process_count, measured)
	best, close = fewest_workers(run, {'processes': most}, most)
	if best is None:
		give_up_tuning(tl, most)
	process_count, measured = best
	accept_tuning(tl, f"process_count={process_count}", close, measured, targets)
	_finalize_tuning_run(options, tl, process_count, session=session)

def estimate_simultaneous_split(process_count, write_target, read_target):
	total_target = write_target + read_target
	write_count = max(1, min(process_count - 1, int(round(process_count * write_target / total_target))))
	read_count = process_count - write_count
	return write_count, read_count

def tune_simultaneous(options, tl, targets, session):
	# its attempts, and its final run, benchmark generation for this long
	options = options.replace(benchmark_time=SIMULTANEOUS_TUNING_BENCHMARK_TIME)
	max_pc = options.process_count
	directories = options.directories
	run_id = tl.currentDateTime
	# every run reads the layout written here, once, and leaves the tree for the next
	session = dict(session, simultaneous_run_id=run_id, simultaneous_skip_layout=True, simultaneous_skip_cleanup=True)
	both = len(targets) == 2
	write_count, read_count = estimate_simultaneous_split(max_pc, targets['write'], targets['read']) if both else simultaneous_split(max_pc)
	tl.teeprint(f"Simultaneous throughput tuning: {format_throughput(targets, {})}, starting process_count={max_pc} "
		f"({write_count} writers + {read_count} readers{' from target ratio' if both else ''})")
	# the attempts need only the simultaneous pass, whatever passes the final run has beside it
	attempt_options = options.replace(modes=['simultaneous'])
	def run(attempt, counts):
		# with one target its role is tuned, and the other role has the other workers
		writers = counts['write'] if 'write' in counts else max_pc - counts['read']
		readers = counts['read'] if 'read' in counts else max_pc - writers
		result = _run_tuning_main(attempt_options, tl, writers + readers, writers, session=session)
		measured = measure_roles(result, ('write', 'read'), tl)
		tl.teeprint(f"tpt attempt {attempt}: pc={writers + readers} ({writers}w+{readers}r) {format_throughput(measured, targets)}")
		return {role: measured[role] / target for role, target in targets.items()}, (writers, readers, measured)
	try:
		# the split can move to all but one of them reading
		layout_failures = run_layout(options.file_count, options.file_size, directories, run_id, range(max_pc - 1),
			options.quiet, options.zeros, tl, options.unique, effective_block_size(options.block_size, options.file_size),
			options.verify)
		if layout_failures:
			sys.exit(1)
		start = {'write': write_count, 'read': read_count}
		best, close = fewest_workers(run, {role: start[role] for role in targets}, max_pc if both else max_pc - 1)
		if best is None:
			give_up_tuning(tl, max_pc)
		write_count, read_count, measured = best
		accept_tuning(tl, f"{write_count} writers + {read_count} readers", close, measured, targets)
		_finalize_tuning_run(options, tl, write_count + read_count, write_count, session=session)
	finally:
		to_the_end(cleanup_simultaneous_tree, directories, run_id)
		tl.teeprint("Simultaneous mode: cleaned up temporary files.")

def tune_for_targets(options, tl, write_target, read_target):
	# asked once for every run of the tuning, which has at most this many processes
	process_count, notes = check_run(options, tl, scan_run_files(options), tuning=True)
	targets = {role: target for role, target in (('write', write_target), ('read', read_target)) if target}
	options = options.replace(process_count=process_count)
	if 'simultaneous' in options.modes:
		# only its final run comes to files that stay, and cleans them up
		tune_simultaneous(options, tl, targets, {'notes': notes})
		return
	try:
		# clean up once at the end, not in each run: a read attempt would have to lay its files out again
		tune_process_count(options.replace(cleanup=False), tl, targets, {'notes': notes})
	finally:
		if options.cleanup:
			to_the_end(cleanup_run, options, process_count)

def parse_size_arg(size_arg, unitless_as_mb=True):
	size_arg = str(size_arg).strip().lower()
	if 'm' in size_arg:
		return int(float(size_arg.partition('m')[0]) * 1024 * 1024)
	if 'g' in size_arg:
		return int(float(size_arg.partition('g')[0]) * 1024 * 1024 * 1024)
	if 'k' in size_arg:
		return int(float(size_arg.partition('k')[0]) * 1024)
	if 't' in size_arg:
		return int(float(size_arg.partition('t')[0]) * 1024 * 1024 * 1024 * 1024)
	if 'b' in size_arg and size_arg.partition('b')[0].replace('.', '', 1).isdigit():
		return int(float(size_arg.partition('b')[0]))
	if unitless_as_mb:
		return int(float(size_arg) * 1024 * 1024)
	return int(float(size_arg))

def start_at_arg(value):
	try:
		number = float(value)
	except ValueError:
		raise argparse.ArgumentTypeError(f"invalid epoch seconds: {value!r}")
	if not math.isfinite(number) or number <= time.time():
		raise argparse.ArgumentTypeError(f"must be a time in the future (epoch seconds), got {value}")
	return number

def positive_int(value):
	number = int(value)
	if number < 1:
		raise argparse.ArgumentTypeError(f"must be at least 1, got {value}")
	return number

def size_arg(value):
	try:
		number = parse_size_arg(value, unitless_as_mb=True)
	except (ValueError, OverflowError):
		raise argparse.ArgumentTypeError(f"invalid size value: {value!r}")
	if number < 1:
		raise argparse.ArgumentTypeError(f"must be at least 1 byte, got {value}")
	return number

def climain():
	default_file_size_str = '30'
	default_file_count = 50
	default_process_count = 36

	parser = argparse.ArgumentParser(description="Test total disk bandwidth. Default mode is write (w). Comprehensive mode: write -> move -> stat -> read")
	parser.add_argument("-fs","--file_size", type=size_arg, help="File size (default:30), defaults to mb, can specify in t(b),g(b),m(b),k(b),b", default=None)
	parser.add_argument("-bs","--block_size", type=size_arg, help="Write and read each file in calls of this size instead of the whole file in one call (default): each worker reads into one buffer of this size and writes from a pool of 16 MiB of test data and one block (or the file size), so the file does not repeat within any 16 MiB. Same units as -fs", default=None)
	parser.add_argument("-fc","--file_count", type=positive_int, help="Number of files to create and read per process (default:50)",default=None)
	parser.add_argument("-t",'-pc',"--process_count", type=positive_int, help="Number of processes to run concurrently (default:36)", default=None)
	parser.add_argument("-ts","--total_size", type=size_arg, help="Total size target. What is omitted of -fc, -fs and -pc is calculated to fit it, in that order and only as far as needed.")
	parser.add_argument('-d',"--directory", action='append', type=str, help="Directory to put the files in. Repeat -d to round-robin workers across directories (default:<pwd>)", default=None)
	parser.add_argument('-ld',"--log_directory", type=str, help="Directory to put the log files in (default:/var/log/)", default='/var/log/')
	parser.add_argument("mode", nargs='*', type=str, help="""The mode the script will operate in (default: write / w).
 COMPREHENSIVE: per-thread write -> move -> stat -> read (what your code sees).
 WRITE: batched all-thread write.
 READ: batched all-thread read.
 INDEX: creates --file_count index folders, stat each, then delete.
 META / M: create, stat, then unlink --file_count empty files per process, each as its own timed pass (keys meta_create, meta_stat, meta_unlink); -fs does not apply.
 RWI / WRI: run write, then read, then index sequentially in batch mode.
 SIMULTANEOUS / S: layout write pass for read files, then concurrent write+read on separate files; cleans up afterward.""",choices=['read', 'write','random','index','meta','m','benchmark','comprehensive','simultaneous','r','w','rw','wr','i','rwi','wri','c','b','s'], default="w")
	parser.add_argument("-q","--quiet", action="store_true", help="Kept for compatibility: quiet is the default. Use -v for per-file output",default=True)
	parser.add_argument("-v","--verbose", action="store_true", help="Verbose output",default=False)
	parser.add_argument("-S",'--stealth', action="store_true", help="Suppress verbose output and verbose log file; errors go to stderr",default=False)
	parser.add_argument('-nl',"--no_log", action="store_true", help="Do not write log files",default=False)
	parser.add_argument('-nr',"--no_report", action="store_true", help="Do not write report files",default=False)
	parser.add_argument('-tl',"--timeline", action="store_true", help="Also write <report name>_ops.csv, the start time, duration and error of every operation, even with -nr or -S. Costs up to about %d bytes of memory per operation" % max(TIMELINE_BYTES_PER_OP.values()),default=False)
	parser.add_argument("-z","--zeros", action="store_true", help="Use zeros instead of random numbers. Use this if you are sure no write compression is available. Potentially higher write accuracy.",default=False)
	parser.add_argument("-u","--unique_files", action="store_true", help="Stamp every 512-byte block with (file, block, worker) so no two blocks of the run are identical. Use on storage that deduplicates (iotest warns when it detects some). Adds a few ms per 30 MiB file to sync times.",default=False)
	parser.add_argument("--verify", action="store_true", help="End every file with a CRC-32 of its other bytes and check it on every read, in this run or a later one, to detect bit flips and torn or misplaced writes. Implies -u. Needs a file size of at least 28 bytes; files written without --verify fail the check",default=False)
	parser.add_argument("-j","--json", dest="json_path", metavar="PATH", type=str, help="Write a JSON summary of the run to PATH after the text report. Use - for stdout (with -S, stdout then carries only the JSON)",default=None)
	parser.add_argument("-cl","--cleanup", action="store_true", help="Delete the test files when the run ends (default: keep them, so a later read run can reuse them)",default=False)
	parser.add_argument('-addr',"--message_end_point_address", type=str, help="The end point address of the message")
	parser.add_argument('--threshold_to_report_anomaly', type=float, help="The threshold to report if 1 percent high is higher then 1 percent low * <threshold_to_report_anomaly>",default=0)
	parser.add_argument('-bt',"--benchmark_time", type=int, help="The time in seconds to run the benchmark for file generation speed",default=5)
	parser.add_argument("-wtpt", "--write_target_throughput", type=size_arg,
		help="Target sync write throughput (e.g. 500m, 2g). Auto-tunes the first write pass.")
	parser.add_argument("-rtpt", "--read_target_throughput", type=size_arg,
		help="Target sync read throughput (e.g. 500m, 2g). Auto-tunes the first read pass.")
	parser.add_argument("--start_at", type=start_at_arg, metavar="EPOCH", default=None,
		help="Start the first timed pass at this time, in seconds since the Unix epoch (e.g. $(date -d '+1 min' +%%s)), so several hosts start together. Clocks must be in sync")
	parser.add_argument("-V","--version", action="version", version=f"%(prog)s {version} @ {COMMIT_DATE} with teeLogger {Tee_Logger.version} {' and numpy ' if numpy_available else ''} by pan@zopyr.us")
	args = parser.parse_args()
	show_any_text()
	# if we are on windows, set the log directory to the current directory
	if os.name == 'nt':
		args.log_directory = os.getcwd()
	if args.verbose:
		args.quiet = False
	if args.stealth:
		args.quiet = True
		args.no_report = True
	if args.no_log:
		args.log_directory = '/dev/null'
	tl = Tee_Logger.teeLogger(systemLogFileDir=args.log_directory,programName='iotest',compressLogAfterMonths=1,deleteLogAfterYears=3,suppressPrintout=args.stealth,noLog=args.no_log,in_place_compression=True)
	if args.stealth:
		# the errors are what says why a run exits 1: they go to stderr, beside the log
		log_error = tl.teeerror
		def teeerror(msg):
			log_error(msg)
			print(msg, file=sys.stderr)
		tl.teeerror = teeerror
	logged_args = dict(vars(args))
	if args.message_end_point_address:
		logged_args['message_end_point_address'] = address_host(args.message_end_point_address)
	tl.info(f'Arguments: {logged_args}')
	file_size_specified = args.file_size is not None
	file_count_specified = args.file_count is not None
	process_count_specified = args.process_count is not None

	args.file_size = args.file_size if file_size_specified else parse_size_arg(default_file_size_str)
	args.file_count = args.file_count if file_count_specified else default_file_count
	args.process_count = args.process_count if process_count_specified else default_process_count

	if args.total_size is not None:
		total_size = args.total_size
		if file_size_specified and file_count_specified and process_count_specified:
			tl.teelog("Warning | iotest: -ts/--total_size is ignored because -fs, -fc, and -pc/-t are all explicitly set.", level='warning')
		else:
			# the first of these that was not given is worked out from the other two; when even 1 of it is too much, the
			# next one is too. -fs, -fc, -pc and -ts are each at least 1
			for given, name, option in ((file_count_specified, 'file_count', '-fc'), (file_size_specified, 'file_size', '-fs'),
					(process_count_specified, 'process_count', '-t/-pc')):
				if given:
					continue
				size_of_one = args.file_count * args.file_size * args.process_count // getattr(args, name)
				value = max(total_size // size_of_one, 1)
				setattr(args, name, value)
				value_text = f'{format_bytes(value)}B' if name == 'file_size' else value
				tl.teelog(f"Adjusted {option} to {value_text} to fit total_size {format_bytes(total_size)}B", level='info')
				if size_of_one <= total_size:
					break
			else:
				planned = args.file_count * args.file_size * args.process_count
				tl.teelog(f"Warning | iotest: with the settings given this run takes at least {format_bytes(planned)}B, "
					f"more than total_size {format_bytes(total_size)}B", level='warning')
	# after -ts, which can set the file size
	if args.verify and args.file_size < 28:
		parser.error(f"--verify requires a file size of at least 28 bytes, got {args.file_size}")

	modes = parse_modes(args.mode)
	# after -ts, which can set the process count
	if 'simultaneous' in modes and args.process_count < 2:
		# the count is -pc's, or what -ts worked out when -pc was not given
		got = f", got -pc {args.process_count}" if process_count_specified else f"; -ts worked the process count out to {args.process_count} (give -pc, or a larger -ts)"
		parser.error(f"simultaneous mode needs at least 2 processes (a writer and a reader){got}")
	write_target = None
	read_target = None
	if args.write_target_throughput is not None:
		if not supports_write_throughput_tuning(modes):
			parser.error("-wtpt/--write_target_throughput requires a mode with a write pass (write, rw, comprehensive, simultaneous, etc.)")
		write_target = args.write_target_throughput
	if args.read_target_throughput is not None:
		if not supports_read_throughput_tuning(modes):
			parser.error("-rtpt/--read_target_throughput requires a mode with a read pass (read, rw, comprehensive, simultaneous, etc.)")
		read_target = args.read_target_throughput
	throughput_tuning = write_target is not None or read_target is not None
	if throughput_tuning and args.start_at is not None:
		parser.error("--start_at cannot be combined with throughput tuning")
	# without -d, args.directory is None and RunOptions uses the current directory
	options = RunOptions(file_size=args.file_size, file_count=args.file_count, process_count=args.process_count,
		modes=modes, directories=args.directory, quiet=args.quiet, zeros=args.zeros, stealth=args.stealth,
		message_end_point_address=args.message_end_point_address, no_report=args.no_report,
		threshold_to_report_anomaly=args.threshold_to_report_anomaly, benchmark_time=args.benchmark_time,
		unique=args.unique_files, cleanup=args.cleanup, json_path=args.json_path, start_at=args.start_at,
		block_size=args.block_size, verify=args.verify, timeline=args.timeline)
	# -S keeps the run settings out of the output, in the log only
	echo = tl.info if args.stealth else tl.teeprint
	echo(f'Running in {modes} modes...')
	echo(f'File size: {format_bytes(options.file_size)}B')
	if options.block_size is not None:
		echo(f'Block size: {format_bytes(options.block_size)}B')
	echo(f'Number of files: {options.file_count}')
	echo(f'Number of processes: {options.process_count}')
	if write_target is not None:
		echo(f'Write target throughput: {format_bytes(write_target)}B/s')
	if read_target is not None:
		echo(f'Read target throughput: {format_bytes(read_target)}B/s')
	if 'benchmark' not in modes and len(modes) == 1:
		echo(f'Writing to {", ".join(options.directories)}')
	handle_stop_signals(stop_run)
	result = None
	try:
		if throughput_tuning:
			tune_for_targets(options, tl, write_target, read_target)
		else:
			result = run_iotest(options, tl=tl)
	finally:
		# none is left, unless a second Ctrl+C came while they were ended
		end_processes(multiprocessing.active_children())
		# after -cl too: a clean-up that was cut short (a second Ctrl+C) leaves files
		hints = left_trees_hint(options.directories), leftover_hint(options.directories, largest_worker_run, options.file_count)
		for hint in filter(None, hints):
			tl.teeprint(hint)
		# a stop that Python dropped after the last pass's start (in the callback of an object that goes away)
		check_stopped()
	if result is not None and (total_failed_ops(result) or result['report_errors']):
		sys.exit(1)
	
if __name__ == "__main__":
	climain()