#!/usr/bin/env python3
"""Moving ASCII art places for your terminal, in Gruvbox colours.

  python3 play.py                       the lake, the mountain and the room in turns, at the time of day it is now
  python3 play.py room rain 21          one place, a weather and an hour
  python3 play.py mountain --gif out.gif 6     6 seconds as a GIF (needs ffmpeg)

Places:  lake  mountain  room
Weather: clear clouds wind rain storm rainbow snow fog aurora stars fireflies
Keys:    space next place   w next weather   + - hour   a by itself again   q quit
Options: --blocks  coloured blocks instead of a real picture (for terminals without the kitty graphics protocol, chosen by itself)
         --fps N   pictures a second (25)
"""
import base64, os, select, shutil, subprocess, sys, threading, time, zlib

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(name, "1")
import numpy as np
from PIL import Image

import lakeview
import scenes

PLACES = {"lake": lakeview.Lake, "mountain": scenes.Mountain, "room": scenes.Room}
WEATHER = list(lakeview.WEATHER)
DAY = ("clear", "clouds", "rain", "storm", "rainbow", "clear", "wind", "clouds", "snow", "fog")
NIGHT = ("stars", "aurora", "clear", "clouds", "rain", "storm", "clouds", "snow", "fog", "fireflies")
TURN, EVERY = 120, 80                                # seconds until the next place, and until the next weather
FADE, BLEND = 1.6, 6.0                               # seconds from one to the other
H, W = lakeview.H, lakeview.W
smooth = lambda q: q * q * (3 - 2 * q)


def ahead(place, pause):
    """Draws the animals of the mountain before they are needed, so that no picture waits for them."""
    for _ in place.poses():
        time.sleep(pause)


class Show:
    def __init__(self, place=None, weather=None, hour=None):
        self.fixed, self.kind, self.hour = place, weather, hour
        self.views = {}
        if place in (None, "mountain"):
            self.view("mountain")                    # now, while nothing is seen yet: about 3 seconds
        self.t0 = time.time()
        self.place, self.before, self.turned = place or "lake", None, -99.0
        self.goal = self.now = self.numbers()
        self.old, self.changed, self.last = self.now, -99.0, {}
        self.at = self.clock()

    def clock(self):
        n = time.localtime()
        return self.hour if self.hour is not None else n.tm_hour + n.tm_min / 60

    def weather(self):
        h = self.clock()
        story = NIGHT if h < 6.2 or h > 18.2 else DAY
        return self.kind or story[int((time.time() - self.t0) // EVERY) % len(story)]

    def numbers(self):
        return np.array(lakeview.WEATHER[self.weather()], lakeview.F)

    def view(self, name):
        if name not in self.views:
            first, place = not self.views, PLACES[name]()
            self.views[name] = place
            if name == "mountain" and first:
                ahead(place, 0)
            elif name == "mountain":                 # another place is on the screen: slowly, beside it
                threading.Thread(target=ahead, args=(place, 0.12), daemon=True).start()
        return self.views[name]

    def frame(self, t):
        goal = self.numbers()
        if not np.array_equal(goal, self.goal):      # a weather flows into the next one
            self.old, self.goal, self.changed = self.now, goal, t
        self.now = self.old + (goal - self.old) * smooth(min(1, (t - self.changed) / BLEND))
        away = (self.clock() - self.at + 12) % 24 - 12
        self.at = (self.at + max(-0.12, min(0.12, away))) % 24
        names = list(PLACES)
        want = self.fixed or names[int((time.time() - self.t0) // TURN) % len(names)]
        if want != self.place and not self.before:
            new = self.view(want)
            if hasattr(new, "wake"):
                new.wake()
            self.before, self.place, self.turned = self.place, want, t
        img = self.view(self.place).frame(t, self.now, self.at)
        if self.before:
            q = smooth(min(1, (t - self.turned) / FADE))
            img = img.copy()                         # a view paints into the same memory again
            old = self.view(self.before).frame(t, self.now, self.at)
            img = (old * (1 - q) + img * q).astype(np.uint8)
            if q >= 1:
                self.before = None
        return img


def room_for(blocks):
    """The biggest picture with the right shape that fits: columns, rows, the left and the upper margin."""
    cols, rows = shutil.get_terminal_size()
    tall = 2.0                                       # a cell is about twice as high as wide
    if not blocks:
        try:
            import fcntl, struct, termios
            r, c, x, y = struct.unpack("HHHH", fcntl.ioctl(1, termios.TIOCGWINSZ, b"\0" * 8))
            tall = (y / r) / (x / c) if x and y else tall
        except (OSError, ImportError, ZeroDivisionError):
            pass
    w = max(4, min(cols, int((rows - 1) * tall * W / H)))
    h = max(2, min(rows - 1, round(w * H / W / tall)))
    return w, h, (cols - w) // 2, (rows - 1 - h) // 2


def as_blocks(img, w, h, x, y):
    small = np.asarray(Image.fromarray(img).resize((w, h * 2), Image.BOX))
    out = []
    for r in range(h):
        line, last = [f"\033[{y + r + 1};{x + 1}H"], None
        for (a, b, c), (d, e, f) in zip(small[2 * r].tolist(), small[2 * r + 1].tolist()):
            now = f"\033[38;2;{a};{b};{c};48;2;{d};{e};{f}m"
            line.append(("" if now == last else now) + "▀")
            last = now
        out.append("".join(line) + "\033[0m")
    return "".join(out)


def as_picture(img, w, h, x, y, n):
    """The kitty graphics protocol. Two pictures take turns, so that there is no gap between them."""
    data = base64.b64encode(zlib.compress(img.tobytes(), 1)).decode()
    parts = [data[i:i + 4096] for i in range(0, len(data), 4096)]
    out = [f"\033[{y + 1};{x + 1}H"]
    for i, part in enumerate(parts):
        head = f"a=T,f=24,o=z,s={img.shape[1]},v={img.shape[0]},i={7301 + n % 2},c={w},r={h},C=1,q=2," if i == 0 else ""
        out.append(f"\033_G{head}m={int(i < len(parts) - 1)};{part}\033\\")
    return "".join(out) + f"\033_Ga=d,d=I,i={7301 + (n + 1) % 2},q=2\033\\"


def gif(show, file, seconds):
    fps = 14
    run = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(fps), "-i", "-",
                            "-vf", "split[a][b];[a]palettegen=max_colors=200[p];[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle", file], stdin=subprocess.PIPE)
    for i in range(int(seconds * fps)):
        run.stdin.write(show.frame(20 + i / fps).tobytes())
    run.stdin.close()
    sys.exit(run.wait())


def play(show, blocks, fps):
    import termios, tty
    old, start, n, size = termios.tcgetattr(0), time.monotonic(), 0, None
    try:
        tty.setcbreak(0)
        sys.stdout.write("\033[?1049h\033[?25l\033[2J")
        due = time.monotonic()
        while True:
            t = time.monotonic() - start
            img, here = show.frame(t), room_for(blocks)
            clear = "\033[2J" if here != size else ""
            size, n = here, n + 1
            help_ = f"{show.place} · {show.weather()} · {show.clock():02.0f}h     space place   w weather   + - hour   a auto   q quit"
            sys.stdout.write("\033[?2026h" + clear + (as_blocks(img, *here) if blocks else as_picture(img, *here, n))
                             + f"\033[{shutil.get_terminal_size().lines};1H\033[38;2;146;131;116m{help_[:shutil.get_terminal_size().columns - 1]}\033[0m\033[K\033[?2026l")
            sys.stdout.flush()
            due = max(due + 1 / fps, time.monotonic())
            while select.select([0], [], [], max(0, due - time.monotonic()))[0]:
                k = os.read(0, 1).decode("latin-1")
                if k in ("q", "\033", ""):
                    return
                if k == " ":
                    names = list(PLACES)
                    show.fixed = names[(names.index(show.place) + 1) % len(names)]
                elif k == "w":
                    show.kind = WEATHER[(WEATHER.index(show.weather()) + 1) % len(WEATHER)]
                elif k in "+=-":
                    show.hour = (round(show.clock()) + (-1 if k == "-" else 1)) % 24
                elif k == "a":
                    show.fixed = show.kind = show.hour = None
    except KeyboardInterrupt:
        pass
    finally:
        sys.stdout.write(("" if blocks else "\033_Ga=d,d=I,i=7301,q=2\033\\\033_Ga=d,d=I,i=7302,q=2\033\\") + "\033[?25h\033[?1049l")
        sys.stdout.flush()
        termios.tcsetattr(0, termios.TCSADRAIN, old)


def main():
    args, place, weather, hour, fps, out = sys.argv[1:], None, None, None, 25.0, None
    term = os.environ.get("TERM", "") + os.environ.get("TERM_PROGRAM", "").lower()
    blocks = "TMUX" in os.environ or not any(x in term for x in ("kitty", "ghostty", "wezterm"))
    while args:
        a = args.pop(0)
        if a in ("-h", "--help"):
            return print(__doc__)
        if a == "--blocks":
            blocks = True
        elif a == "--fps" and args:
            fps = max(1.0, min(60.0, float(args.pop(0))))
        elif a == "--gif" and args:
            out = args.pop(0), float(args.pop(0)) if args and args[0].replace(".", "").isdigit() else 5.0
        elif a in PLACES:
            place = a
        elif a in lakeview.WEATHER:
            weather = a
        elif a.replace(".", "", 1).isdigit() and float(a) <= 24:
            hour = float(a) % 24
        else:
            sys.exit(f"What is {a!r}? See: python3 play.py --help")
    show = Show(place, weather, hour)
    if out:
        return gif(show, *out)
    if not sys.stdout.isatty() or not sys.stdin.isatty():
        sys.exit("This needs a terminal, or --gif file.gif")
    play(show, blocks, fps)


if __name__ == "__main__":
    main()
