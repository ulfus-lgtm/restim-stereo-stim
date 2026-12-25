# Restim

## About this version

**This is an unofficial version of [Restim](https://github.com/diglet48/restim), based on v1.67.**
It plays stereostim audio files on a FOC-Stim, and should feel like an old stereostim box.
Please don't ask the developer of the original for help with it.

What is different:

* **File page**: open an MP3, WAV, FLAC, OGG or AIFF file, and play it in 3-phase mode
  (A = left, B = both, C = right) or 4-phase mode (A and B = left, C and D = right).
  Swap left and right, change the balance, or alternate between the sides.
* **Chart**: see how strong both channels are over time, how fast the rhythm is,
  and when the file suddenly gets stronger.
* **Convert**: save everything the device needs from an audio file in a small `.rstim` file.
  For example, 34 MB become 420 KB. Switch between both while playing to compare them.
* **Soft, Smooth and Previous**: three ways to play a file, from soft to direct.
  You can switch while playing.
* **Presets**: every audio file has its own settings, stored next to it.
  Loading a preset stops the signal and never raises the volume.

What is missing: funscripts, synchronizing with a media player, and sensors
are not in the main window. The button **Original** in the sidebar restarts Restim as the unmodified v1.67,
which has them. This needs git, and a copy made with `git clone`, not a ZIP file.

There is no installer for this version. The releases below are the original Restim.
To run this version, install git and Python 3.10 or newer, and then:

```sh
git clone https://github.com/ulfus-lgtm/restim-stereo-stim.git
cd restim-stereo-stim
./run.sh
```

On Windows, start `run.bat` instead of `./run.sh`. This version was only tested on a Mac with a FOC-Stim.

**Always start with a low volume**, also with files you know. Files, presets and the three ways to play
can feel very different at the same volume.

The rest of this page is from the original Restim.

---

Restim is a realtime e-stim signal generator for multi-electrode setups.

Refer to the [wiki](https://github.com/diglet48/restim/wiki) for help.

## Supported hardware

* Stereostim (three-phase only) and other audio-based devices (Mk312, 2B, ...)
* FOC-Stim
* NeoDK (coming soon)

## Main features

* Control e-stim signals with funscript or user interface.
* Synchronize e-stim with video or games.
* Calibrate signal for your preferred electrode configuration.

## Installation

### Windows
download the latest release package: [Releases][releases]

### Linux 
make sure python 3.10 or newer is installed on your system.  
Download the Restim source code, and execute `run.sh`

### Mac
Grab the latest `.dmg` from [Releases][releases] —
`Restim-arm64.dmg` for Apple Silicon (M1+) or `Restim-x86_64.dmg`
for Intel. Open the DMG and drag Restim.app to Applications.

**First launch** — macOS will block the app because it's not signed
with an Apple Developer ID. Pick one of:

*Option A — System Settings (no terminal required):*

1. Double-click Restim in Applications. You'll get a dialog saying
   it can't be opened or was blocked — dismiss it.
2. Open **System Settings → Privacy & Security**, scroll down to
   the Security section. You'll see a message about Restim being
   blocked, with an **Open Anyway** button. Click it.
3. Confirm with Touch ID or your password, then click **Open** in
   the final dialog.

*Option B — one-line terminal command:*

Open Terminal and paste:

```sh
xattr -dr com.apple.quarantine /Applications/Restim.app
```

Then double-click the app normally. This removes the "downloaded
from the internet" flag that triggers Gatekeeper; it does not
disable Gatekeeper system-wide or require sudo.

Subsequent launches are normal double-clicks either way.

> Older guides mention a "right-click → Open" shortcut. That path
> was removed in macOS Sequoia (15) for apps without a Developer ID
> signature; use one of the options above instead.

[releases]: https://github.com/diglet48/restim/releases

### Development:
install PyCharm and python 3.10 or newer.
Open Settings, python interpreter, and configure a new venv.
Navigate to requirements.txt and install the dependencies. Then run restim.py.