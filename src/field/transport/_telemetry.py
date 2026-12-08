"""Optional RSS telemetry; transport mathematics never depend on this value."""
import os
import resource
from types import SimpleNamespace


class Process:
    def memory_info(self):
        """Read current RSS, falling back to peak RSS when procfs is unavailable."""
        try:
            with open('/proc/self/statm') as stream:
                rss = int(stream.read().split()[1]) * os.sysconf('SC_PAGE_SIZE')
        except (OSError, ValueError, IndexError):
            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        return SimpleNamespace(rss=rss)
