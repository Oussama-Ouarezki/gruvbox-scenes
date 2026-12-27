# gruvbox-scenes

Moving ASCII art places for your terminal, in Gruvbox colours. Every tree, wave and snowflake is a character, and nothing runs in a fixed loop.

**The lake**, here with northern lights

![The lake at night](demo/lake.gif)

**The mountain**: woolly sheep and a lamb graze, look around and dream in the snow, and sometimes a fox, a stag, a bear or somebody else walks by

![The mountain in the snow](demo/mountain.gif)

**The room**: somebody writes code and drinks tea, and the window shows the weather

![The room in the evening](demo/room.gif)

## Install

You need Python 3.10 or newer, on Linux or macOS. On Ubuntu and Debian also `sudo apt install python3-venv`.

    git clone https://github.com/Oussama-Ouarezki/gruvbox-scenes
    cd gruvbox-scenes
    python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
    .venv/bin/python play.py

## Use

    .venv/bin/python play.py                    all places in turns, at the time of day it is now
    .venv/bin/python play.py room rain 21       one place, a weather, an hour
    .venv/bin/python play.py lake --gif lake.gif 5     5 seconds as a GIF (needs ffmpeg)

- **Places:** `lake` `mountain` `room`
- **Weather:** `clear` `clouds` `wind` `rain` `storm` `rainbow` `snow` `fog` `aurora` `stars` `fireflies`
- **Keys:** `space` next place, `w` next weather, `+` `-` hour, `a` by itself again, `q` quit

In [kitty](https://sw.kovidgoyal.net/kitty/), Ghostty and WezTerm you get the sharp picture. Other terminals, and tmux, get the same scene in coloured blocks (your terminal needs true colour). `--blocks` chooses that yourself. I tested it in kitty on Linux.

It looks best with [FiraCode Nerd Font Mono](https://www.nerdfonts.com/). Without it, your normal bold monospace font is used; `SCENES_FONT=/path/to/font.ttf` picks another one.

## How it works

`lakeview.py` draws the lake, the sky and the weather. `scenes.py` has the mountain and the room, and `flock.py` the animals of the mountain. A weather is only a row of numbers, so one flows into the next. Each place has `frame(t, numbers, hour)`, which gives one picture as a NumPy array, so you can use them in your own program:

```python
import numpy as np, lakeview
lake = lakeview.Lake()
picture = lake.frame(0.0, np.array(lakeview.WEATHER["snow"], np.float32), 22.0)   # 375 x 660 x 3
```

Built with help from Claude Code. MIT license.
