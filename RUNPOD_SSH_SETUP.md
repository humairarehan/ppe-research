# 🔐 RunPod SSH Key Setup Guide

Your RunPod API Key: `<YOUR_RUNPOD_API_KEY>`

---

## ✅ Step 1: Generate SSH Key Pair (Windows PowerShell)

Run this command in PowerShell:

```powershell
# Generate SSH key pair
ssh-keygen -t ed25519 -C "vizura-ppe-detection" -f "$HOME\.ssh\runpod_key"

# When prompted for passphrase, press Enter twice (or set a passphrase for security)
```

**What this does:**
- Creates two files:
  - `~/.ssh/runpod_key` (private key - KEEP SECRET!)
  - `~/.ssh/runpod_key.pub` (public key - upload to RunPod)

---

## ✅ Step 2: View Your Public Key

```powershell
# Display the public key
Get-Content "$HOME\.ssh\runpod_key.pub"

# Copy to clipboard
Get-Content "$HOME\.ssh\runpod_key.pub" | Set-Clipboard
```

**Output will look like:**
```
ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIGxxxxxxxxxxxxxx vizura-ppe-detection
```

---

## ✅ Step 3: Add Public Key to RunPod

### **Method A: Web UI (Easiest)**

1. Go to **https://www.runpod.io/console/user/settings**
2. Click **"SSH Keys"** in the left menu
3. Click **"+ New SSH Key"**
4. **Name:** `vizura-detection` (any name)
5. **Public Key:** Paste your public key from Step 2
6. Click **"Add SSH Key"**

### **Method B: Using RunPod API (Command Line)**

```powershell
# Set your RunPod API key
$API_KEY = "<YOUR_RUNPOD_API_KEY>"

# Get your public key
$PUBLIC_KEY = Get-Content "$HOME\.ssh\runpod_key.pub"

# Create JSON body
$body = @{
    name = "vizura-detection"
    public_key = $PUBLIC_KEY
} | ConvertTo-Json

# Add SSH key via RunPod API
$response = Invoke-RestMethod `
    -Uri "https://api.runpod.io/graphql" `
    -Method POST `
    -Headers @{
        "Content-Type" = "application/json"
        "api_key" = $API_KEY
    } `
    -Body @"
mutation {
  userAddPublicKey(input: {
    name: "vizura-detection"
    publicKey: "$($PUBLIC_KEY -replace '"', '\"')"
  }) {
    id
    name
  }
}
"@

Write-Host "SSH Key added successfully!"
$response | ConvertTo-Json
```

---

## ✅ Step 4: Configure SSH Config (Optional but Recommended)

Create/edit `~/.ssh/config`:

```powershell
# Create config file
@"
Host runpod
    HostName YOU_WILL_GET_THIS_FROM_POD
    User root
    Port YOU_WILL_GET_THIS_FROM_POD
    IdentityFile ~/.ssh/runpod_key
    StrictHostKeyChecking no
    UserKnownHostsFile=/dev/null
"@ | Out-File -FilePath "$HOME\.ssh\config" -Encoding UTF8
```

After deploying your pod, RunPod will show:
- `SSH Command: ssh root@1.tcp.runpod.net -p 12345 -i ~/.ssh/runpod_key`

Update your SSH config file with the actual values.

---

## ✅ Step 5: Deploy Pod with SSH Access Enabled

1. Go to **https://www.runpod.io/console/pods**
2. Click **"Deploy"** → **"GPU Pods"**
3. Choose **A100 40GB or 80GB**
4. Select **PyTorch template**
5. ⚠️ **Important:** Check the box: **"SSH Terminal Access"** ✅
6. Click **"Deploy On-Demand"**

---

## ✅ Step 6: Connect to Your Pod

### **Once pod is deployed:**

RunPod dashboard shows:
```
SSH: ssh root@1.tcp.runpod.net -p 12345
```

Connect using your SSH key:

```powershell
# Using the command shown in RunPod dashboard
ssh root@1.tcp.runpod.net -p 12345 -i "$HOME\.ssh\runpod_key"

# Or using SSH config shortcut
ssh runpod
```

**First time connecting:**
- RunPod automatically adds your public key to `~/.ssh/authorized_keys`
- You should connect without password prompt

---

## 🔍 Verify SSH Connection

Once connected to your pod:

```bash
# Verify you're on the pod
whoami
# Should output: root

# Check GPU
nvidia-smi

# Check connectivity
echo "Successfully connected to RunPod!"
```

---

## 📋 Quick Reference

**Your SSH Setup Info:**

```
RunPod API Key: <YOUR_RUNPOD_API_KEY>
Private Key: ~/.ssh/runpod_key (KEEP SECRET!)
Public Key: ~/.ssh/runpod_key.pub (ADD TO RUNPOD)
SSH Config: ~/.ssh/config (Optional)
```

**After pod deployment, you'll get:**

```
Pod SSH Address: ssh root@X.tcp.runpod.net -p XXXXX
Pod ID: pod-XXXXXX
Pod Hostname: X.tcp.runpod.net
Pod Port: XXXXX
```

---

## 🔒 Security Best Practices

✅ **Do:**
- Keep your private key (`runpod_key`) safe
- Use a passphrase for extra security
- Store key backup in secure location
- Regenerate keys periodically

❌ **Don't:**
- Share your private key
- Upload private key anywhere
- Use same key for multiple purposes
- Store keys in cloud without encryption

---

## 🐛 Troubleshooting

### "Connection refused"
```bash
# Wait 2-3 minutes after pod deployment
# Check pod status: Running (not "Loading")
```

### "Permission denied (publickey)"
```bash
# Verify public key is in RunPod account
# Verify correct private key file: ~/.ssh/runpod_key
# Try with verbose mode:
ssh -v root@X.tcp.runpod.net -p XXXXX -i ~/.ssh/runpod_key
```

### "Host key verification failed"
```powershell
# Add to your SSH command:
ssh -o StrictHostKeyChecking=no root@X.tcp.runpod.net -p XXXXX -i ~/.ssh/runpod_key
```

---

## 🚀 Next Steps

1. ✅ **Generate SSH key pair** (Step 1-2)
2. ✅ **Add public key to RunPod** (Step 3)
3. ✅ **Deploy A100 pod** with SSH access enabled (Step 5)
4. ✅ **Connect via SSH** (Step 6)
5. ✅ **Run setup script** (see RUNPOD_QUICKSTART.md)
6. ✅ **Start training!**

---

## 📞 Support

- **RunPod SSH Docs:** https://docs.runpod.io/pod-types/on-demand/connect-to-pod
- **SSH Keygen Docs:** https://man.openbsd.org/ssh-keygen

---

**Ready? Generate your SSH key now!** 🔐
