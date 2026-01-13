import sys
import time

try:
    import colorama
    colorama.just_fix_windows_console()  # enables ANSI in Windows terminals
except ImportError:
    pass

def show_bar(i, total, width=40):
    filled = int(width * i / total)
    bar = "█" * filled + "-" * (width - filled)
    percent = i * 100 / total

    # \r = go to start, \x1b[2K = clear entire line
    sys.stdout.write(f"\r\x1b[2K[{bar}] {percent:6.2f}%")
    sys.stdout.flush()

total = 100
for i in range(total + 1):
    show_bar(i, total)
    time.sleep(0.05)

sys.stdout.write("\nDone!\n")
