"""
Download one star's Gaia DR4 .h5 file from Bhumi
(https://bhumi.flatironinstitute.org), for BatchFit.sh when a star's
astrometry file is missing. Only the Python standard library, so it runs in
xo2 on a compute node.

Usage:  python DownloadOneBhumiH5.py <source_id> <destination .h5 path>

The file is written to <destination>.part.<process id> and renamed to the
destination only once complete and recognisably HDF5, so a cancelled job
leaves no partial .h5 behind. Before the first request it waits a random
0 to InitialDelaySeconds, so that many jobs starting together do not all
ask Bhumi at once; failed requests (timeouts, server errors, rate limiting)
are retried with growing waits, or the server's Retry-After.

Exit status: 0 downloaded (or the file was already there), 2 Bhumi does not
have the star (HTTP 404), 1 failed after MaximumAttempts attempts.

Written by Claude AI Opus 5.5 on prompting by SK on 2026 December 11
"""

import os, sys, time, random
import urllib.error
import urllib.request

DownloadUrl = 'https://bhumi.flatironinstitute.org/dr4/api/download/{}'
MaximumAttempts = 5
RetryWaitSeconds = 60          # 60 s, 120 s, ... plus up to RetryWaitSeconds of random jitter
InitialDelaySeconds = 60
RequestTimeoutSeconds = 300    # Bhumi builds the file before sending it
Hdf5Signature = b'\x89HDF\r\n\x1a\n'

SourceId = sys.argv[1]
Destination = os.path.abspath(sys.argv[2])
if os.path.isfile(Destination):
    print("{} already there".format(Destination))
    sys.exit(0)
os.makedirs(os.path.dirname(Destination), exist_ok=True)
Partial = '{}.part.{}'.format(Destination, os.getpid())

time.sleep(random.uniform(0, InitialDelaySeconds))
for Attempt in range(1, MaximumAttempts + 1):
    WaitSeconds = RetryWaitSeconds * Attempt + random.uniform(0, RetryWaitSeconds)
    try:
        Request = urllib.request.Request(DownloadUrl.format(SourceId), headers={'User-Agent': 'pyGaiafits-batch'})
        with urllib.request.urlopen(Request, timeout=RequestTimeoutSeconds) as Response, open(Partial, 'wb') as PartialFile:
            while True:
                Chunk = Response.read(1 << 20)
                if not Chunk:
                    break
                PartialFile.write(Chunk)
        with open(Partial, 'rb') as PartialFile:
            if PartialFile.read(8) != Hdf5Signature:
                raise ValueError("the response is not an HDF5 file")
        os.replace(Partial, Destination)
        print("Downloaded {} ({:.0f} kB)".format(Destination, os.path.getsize(Destination) / 1e3))
        sys.exit(0)
    except urllib.error.HTTPError as Error:
        if Error.code == 404:
            print("Bhumi has no file for source_id {} (HTTP 404)".format(SourceId))
            sys.exit(2)
        LastError = 'HTTP {}'.format(Error.code)
        RetryAfter = Error.headers.get('Retry-After') if Error.headers else None
        if RetryAfter and RetryAfter.isdigit():
            WaitSeconds = max(WaitSeconds, int(RetryAfter))
    except Exception as Error:
        LastError = ' '.join(str(Error).split())[:200]
    finally:
        if os.path.exists(Partial):
            os.remove(Partial)
    print("Attempt {} of {} for {} failed: {}".format(Attempt, MaximumAttempts, SourceId, LastError), flush=True)
    if Attempt < MaximumAttempts:
        time.sleep(WaitSeconds)
print("Giving up on {} after {} attempts".format(SourceId, MaximumAttempts))
sys.exit(1)
