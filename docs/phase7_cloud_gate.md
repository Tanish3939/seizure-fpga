# Phase 7 gate on a rented cloud machine

This is the HUMAN step of the Phase 7 gate (decisions D71, D80). Vitis HLS does not run on a Mac, so the gate runs on a rented Google Cloud machine with Ubuntu Linux.

Expect about half a day, mostly waiting: about an hour to install Vivado, then a few hours for the gate. It should use a few dollars of Google's free-trial credit.

You need:

- **A Google account, and a card** for Google Cloud's identity check. The free trial bills nothing unless you upgrade by hand, so don't click Activate or Upgrade.
- **A free AMD account,** to download Vivado.
- **`hw/build/phase7_upload.tar.gz` from the Mac.** It holds the code as a git bundle, plus the three patient vector sets, which are not in git. The cloud machine needs no GitHub login.

Paste each code block into the cloud machine's terminal.

## 1. Create the machine

1. Open <https://console.cloud.google.com>, sign in, and start the free trial if it offers one.
2. Open the menu (☰), then Compute Engine, then VM instances. If it asks to enable the Compute Engine API, enable it and wait a minute.
3. Click Create instance and set:
   - **Name:** `vivado-gate`.
   - **Region:** `us-central1` (Iowa), one of the cheapest; any zone.
   - **Machine type:** E2, `e2-standard-8` (8 vCPUs, 32 GB memory). If Google refuses it over a quota, use `e2-standard-4`; everything then takes longer.
   - **Boot disk** (under OS and storage): click Change. Set these, then click Select:
     - Operating system: Ubuntu.
     - Version: Ubuntu 22.04 LTS, the x86/64 one, not Arm64.
     - Disk type: Balanced persistent disk.
     - Size: 200 GB.
   - **Everything else:** leave it at the defaults. Keep the provisioning model at Standard, not Spot: Google can stop a Spot machine in the middle of a run.
4. Click Create. When the machine shows a green tick, click SSH in its row. A terminal opens in a browser window, and the rest happens there.

## 2. Prepare Ubuntu

```bash
sudo apt-get update
sudo apt-get install -y git make build-essential gcc-multilib g++-multilib libtinfo5 libncurses5 \
    locales tmux curl libx11-6 libxext6 libxrender1 libxtst6 libxi6 libfreetype6 fontconfig
sudo locale-gen en_US.UTF-8
curl -LsSf https://astral.sh/uv/0.13.13/install.sh | sh
```

Vivado's tools need `libtinfo5` and `libncurses5` on Ubuntu 22.04. uv runs the project's Python; 0.13.13 is the version CI uses.

If apt says it could not get a lock, Ubuntu is still updating itself after its first start. Wait a few minutes and run the block again.

## 3. Upload the code and the patient vector sets

In the SSH window, click Upload file at the top. On your Mac, choose `phase7_upload.tar.gz` in Desktop → seizure control AI → seizure-fpga → hw → build. Then:

```bash
tar -xzf ~/phase7_upload.tar.gz -C ~
git clone -b main ~/phase7_upload/seizure-fpga.bundle ~/seizure-fpga
cp -R ~/phase7_upload/vectors/. ~/seizure-fpga/vectors/
ls ~/seizure-fpga/vectors
```

The last line should list `chb06 chb07 chb23 sample`. Keep the repository at `~/seizure-fpga`, because `run_hls.tcl` refuses a path with a space in it.

## 4. Install Vivado and Vitis HLS

Use 2023.1, the newest version the spec allows (D0). If your board's PYNQ image documents 2022.2, use that instead, and change 2023.1 to 2022.2 everywhere below.

1. **Download the installer on your Mac.** On AMD's download page (<https://www.xilinx.com/support/download.html>), open Vivado Archive, then 2023.1. Download the Linux Self Extracting Web Installer: a `.bin` file of about 270 MB, not the 100 GB single-file download. AMD asks you to sign in, and for your name and address (US export rules).
2. **Upload it** to the cloud machine with Upload file, as in step 3.
3. **Unpack the installer** and make the install folder:

   ```bash
   chmod +x ~/*Unified_2023.1*_Lin64.bin
   ~/*Unified_2023.1*_Lin64.bin --keep --noexec --target ~/xinstall
   sudo mkdir -p /tools/Xilinx && sudo chown "$USER" /tools/Xilinx
   cd ~/xinstall
   ```

4. **Sign the installer in** to your AMD account. It asks for your AMD email and password; type them yourself:

   ```bash
   ./xsetup -b AuthTokenGen
   ```

5. **Write the install settings.** When asked, choose Vivado, then Vivado ML Standard: it is free, covers the PYNQ-Z2's chip and includes Vitis HLS. The `sed` line keeps only the Zynq-7000 devices, the PYNQ-Z2's family, which makes the download and the install much smaller.

   ```bash
   ./xsetup -b ConfigGen
   sed -i -E '/^Modules=/ s/((Virtex|Kintex|Artix|Spartan|Versal|Zynq UltraScale|Kria|Engineering Sample)[^:,]*):1/\1:0/g' ~/.Xilinx/install_config.txt
   grep '^Modules=' ~/.Xilinx/install_config.txt
   ```

   The last line should show `Zynq-7000:1`, and `:0` after every other device family.

6. **Install.** It downloads as it goes and takes about an hour:

   ```bash
   ./xsetup --agree XilinxEULA,3rdPartyEULA --batch Install --config ~/.Xilinx/install_config.txt
   ```

   - If it stops because an agreement is missing, add the name it gives to the `--agree` list and run it again.
   - A warning that this exact Ubuntu release is not on AMD's list is harmless.
   - If it sits for a long time at "Generating installed device list", check that `libtinfo5` and `libncurses5` from step 2 installed.

## 5. Run the gate

Start a tmux session, so the gate keeps running if the browser window closes:

```bash
tmux new -s gate
```

If the window closes, open SSH again and run `tmux attach -t gate`.

Set up the tools. Do this in every new tmux session or SSH window:

```bash
source /tools/Xilinx/Vitis_HLS/2023.1/settings64.sh
source /tools/Xilinx/Vivado/2023.1/settings64.sh
export PATH="$HOME/.local/bin:$PATH" LIBRARY_PATH=/usr/lib/x86_64-linux-gnu LANG=en_US.UTF-8
cd ~/seizure-fpga && command -v vitis_hls vivado uv
```

The last line should print three paths. `LIBRARY_PATH` is AMD's fix for C simulation failing to link on Ubuntu (`cannot find crt1.o`).

Then, once:

```bash
make setup
```

Record what is being tested, then run the gate:

```bash
{ git rev-parse HEAD; git status --porcelain; } > ~/phase7_commit.txt
make -k hls-csim hls-cosim hls-ip 2>&1 | tee ~/phase7_gate.log; echo "make exit status: ${PIPESTATUS[0]}" | tee -a ~/phase7_gate.log
```

It runs C simulation on four vector sets, then synthesis, the budget check, co-simulation and the IP export. `-k` keeps it going past a failure, so one run collects every report. Co-simulation is the long part: about 35 million simulated cycles, which can take a few hours. It has finished when it prints `make exit status`; 0 means every step passed.

## 6. Send back the results

Whether it passed or failed, pack the log and the reports:

```bash
tar --ignore-failed-read -czf ~/phase7_results.tar.gz -C ~ phase7_gate.log phase7_commit.txt -C ~/seizure-fpga/hw/build hls_csim/solution1/csim/report hls/solution1/syn/report hls/solution1/sim/report ip; echo ~/phase7_results.tar.gz
```

Click Download file at the top of the SSH window, and paste the path it printed. The file lands in your Mac's Downloads folder. Tell Claude, which checks the reports and logs the gate.

## 7. Stop the machine

In VM instances, click ⋮ next to `vivado-gate`, then Stop.

- **Stopped,** the machine keeps Vivado for Phase 8 and costs only its disk, about $20 of credit a month for 200 GB.
- **Deleted,** it is gone with everything on it. Delete it once you no longer need hardware builds.

The free trial ends after 90 days or $300, whichever comes first. Google deletes what is left 30 days later, unless you upgrade.

## Taking a fix

If the gate fails, Claude fixes the code and makes a new `phase7_upload.tar.gz`. Upload it as in step 3, then:

```bash
tar -xzf ~/phase7_upload.tar.gz -C ~ && git -C ~/seizure-fpga pull --ff-only
```

Then run the gate as in step 5. In a new tmux session or SSH window, set up the tools first.

## Making the package (Claude, on the Mac)

From the repository folder, on a clean tree, after the code is committed:

```bash
rm -rf hw/build/phase7_upload && mkdir -p hw/build/phase7_upload/vectors \
  && git bundle create hw/build/phase7_upload/seizure-fpga.bundle HEAD main \
  && cp -R vectors/chb06 vectors/chb07 vectors/chb23 hw/build/phase7_upload/vectors/ \
  && COPYFILE_DISABLE=1 tar --no-xattrs -czf hw/build/phase7_upload.tar.gz -C hw/build phase7_upload
```
