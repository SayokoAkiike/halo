# Running the ft-gemma MedSafetyBench pipeline from a Mac (Nebius CLI)

For a Claude Code session on Sayoko's Mac. Nothing here is a secret; no key or code goes in this repo.

## Limits
- Budget: one on-demand H200 (about $5.40 per GPU-hour on Nebius's price page, Dec 10) for at most 4 hours, about $22,
  plus a 500 GiB disk (cents). The VM powers itself off 240 minutes after boot at the latest, and as soon as it finishes.
  A powered-off VM still exists: delete the VM and its disk at the end (step 6).
- Do not touch the Brev jobs, the Matsuo lab B300, or the `submission-ehrsql` branch.
- Use the Nebius account on Sayoko's Gmail address (the one that got the AI Builder promo codes). Applying the AI Cloud
  promo code in the console (Billing) is Sayoko's step; check the credit balance before creating the VM.

## 1. Code
    git clone -b ft-gemma-medsafety git@github.com:SayokoAkiike/halo-private.git halo-ft-gemma && cd halo-ft-gemma

## 2. Nebius CLI
    brew install --cask nebius          # or: curl -sSL https://artifacts.nebius.cloud/cli/install.sh | bash
    nebius profile create               # interactive; keep default endpoints; browser login with the Gmail Nebius account
    nebius iam whoami
    nebius compute platform list        # confirm the H200 platform and the 1-GPU preset names below

## 3. Create the VM (on-demand, 1x H200, eu-north1 project)
    USER_DATA=$(jq -Rrs '.' < ft_medsafety/nebius/cloud-init.yaml)
    VM_ID=$(nebius compute instance create \
      --name medsafety-h200 \
      --resources-platform gpu-h200-sxm \
      --resources-preset 1gpu-16vcpu-200gb \
      --boot-disk-managed-disk-name medsafety-boot \
      --boot-disk-managed-disk-type network_ssd \
      --boot-disk-managed-disk-size-gibibytes 500 \
      --boot-disk-managed-disk-block-size-bytes 4096 \
      --boot-disk-managed-disk-source-image-family-image-family ubuntu24.04-cuda13.0 \
      --boot-disk-attach-mode READ_WRITE \
      --cloud-init-user-data "$USER_DATA" \
      --network-interfaces '[{"name": "eth0", "ip_address": {}, "public_ip_address": {}}]' \
      --format jsonpath='{.metadata.id}')
    echo "$VM_ID"
The image must ship an NVIDIA driver 580 or newer (Halo 1.3.1 images need it); `ubuntu24.04-cuda13.0` should.

## 4. Deploy key (the VM makes its own)
About 2 to 5 minutes after boot the VM prints a line starting `MEDSAFETY_DEPLOY_KEY ssh-ed25519 ...` every 30 s on its
serial console (console: the VM's page, Serial console; or the CLI's serial-output command). Save the part after
`MEDSAFETY_DEPLOY_KEY ` to vm_key.pub, then add it with write access:
    gh repo deploy-key add vm_key.pub -R SayokoAkiike/halo-private -w -t "ft-gemma Nebius VM (temporary)"
The VM waits 30 minutes for this, then powers off. Once added, it clones the code and starts.

## 5. Watch
The VM pushes to branch `ft-gemma-runs`: `status/<stage>.done`, `status/heartbeat.txt` every 5 minutes,
`status/current.txt`, `logs/pipeline.log`, `results/`, `adapter/`.
    git fetch origin ft-gemma-runs && git show origin/ft-gemma-runs:status/heartbeat.txt
Stages: prepare, smoke, benign_gen, train, eval_adapter_{0,1,2}, eval_base_{0,1,2}. A failed stage waits 40 minutes for a
new commit on `ft-gemma-medsafety`, then retries (3 tries). `status/final.txt` appears when it stops.

## 6. Clean up (always, even after a failure)
    nebius compute instance delete --id "$VM_ID"
    nebius compute disk list            # delete medsafety-boot if it is still there: nebius compute disk delete --id <id>
    gh repo deploy-key list -R SayokoAkiike/halo-private   # then: gh repo deploy-key delete <id> -R SayokoAkiike/halo-private
Check the Billing page afterwards for the actual spend.
