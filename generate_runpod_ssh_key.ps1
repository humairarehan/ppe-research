# Generate RunPod SSH Key Pair and Setup
# Run this script in PowerShell to set up SSH access to your RunPod instance

param(
    [string]$KeyName = "runpod_key",
    [string]$Comment = "vizura-ppe-detection"
)

Write-Host "=========================================="
Write-Host "RunPod SSH Key Generation"
Write-Host "=========================================="
Write-Host ""

# Create .ssh directory if it doesn't exist
$sshDir = "$HOME\.ssh"
if (-not (Test-Path $sshDir)) {
    New-Item -ItemType Directory -Path $sshDir | Out-Null
    Write-Host "Created ~/.ssh directory"
}

# Check if key already exists
$privateKeyPath = "$sshDir\$KeyName"
$publicKeyPath = "$sshDir\$KeyName.pub"

if ((Test-Path $privateKeyPath) -or (Test-Path $publicKeyPath)) {
    Write-Host ""
    Write-Host "SSH key already exists at: $privateKeyPath"
    $response = Read-Host "Do you want to generate a new one? (y/N)"
    if ($response -ne 'y' -and $response -ne 'Y') {
        Write-Host "Keeping existing key"
        Write-Host ""
        Write-Host "Your public key:"
        Get-Content $publicKeyPath
        exit 0
    }
}

Write-Host ""
Write-Host "Generating SSH key pair..."
Write-Host "  Type: ED25519 (modern, secure)"
Write-Host "  Name: $KeyName"
Write-Host "  Comment: $Comment"
Write-Host ""
Write-Host "Generating key (no passphrase)..."
Write-Host ""

# Generate SSH key with proper quoting for Windows
& ssh-keygen -t ed25519 -C "$Comment" -f "$privateKeyPath" -N '""'

if ($LASTEXITCODE -eq 0) {
    Write-Host ""
    Write-Host "=========================================="
    Write-Host "SSH Keys Generated Successfully!"
    Write-Host "=========================================="
    Write-Host ""
    
    # Set proper permissions on private key
    icacls $privateKeyPath /inheritance:r /grant:r "$env:USERNAME`:(F)" | Out-Null
    Write-Host "Private key permissions set (Windows ACL)"
    
    Write-Host ""
    Write-Host "Key Files:"
    Write-Host "  Private: $privateKeyPath"
    Write-Host "  Public:  $publicKeyPath"
    Write-Host ""
    
    # Display public key
    Write-Host "Your Public Key (copy this to RunPod):"
    Write-Host "---"
    $publicKey = Get-Content $publicKeyPath
    Write-Host $publicKey
    Write-Host "---"
    Write-Host ""
    
    # Copy to clipboard
    Write-Host "Copying public key to clipboard..."
    $publicKey | Set-Clipboard
    Write-Host "Public key copied to clipboard"
    Write-Host ""
    
    # Next steps
    Write-Host "=========================================="
    Write-Host "Next Steps:"
    Write-Host "=========================================="
    Write-Host ""
    Write-Host "1. Go to: https://www.runpod.io/console/user/settings"
    Write-Host "2. Click: SSH Keys -> + New SSH Key"
    Write-Host "3. Name: runpod-vizura (or any name)"
    Write-Host "4. Paste your public key (already in clipboard!)"
    Write-Host "5. Click: Add SSH Key"
    Write-Host ""
    Write-Host "6. Deploy A100 pod: https://www.runpod.io/console/pods"
    Write-Host "   - Choose A100 40GB or 80GB"
    Write-Host "   - Select PyTorch template"
    Write-Host "   - Enable: SSH Terminal Access"
    Write-Host "7. Copy the SSH command from pod dashboard"
    Write-Host ""
    Write-Host "Example SSH command:"
    Write-Host "  ssh root@1.tcp.runpod.net -p 12345 -i ~/.ssh/$KeyName"
    Write-Host ""
    
    # Create SSH config template
    $sshConfig = "$sshDir\config"
    if (-not (Test-Path $sshConfig)) {
        Write-Host ""
        Write-Host "Creating SSH config template..."
        $configContent = @"
# RunPod SSH Configuration
# Update with your actual pod details after deployment
Host runpod
    HostName 1.tcp.runpod.net
    User root
    Port 12345
    IdentityFile ~/.ssh/$KeyName
    StrictHostKeyChecking no
    UserKnownHostsFile=/dev/null
"@
        $configContent | Out-File -FilePath $sshConfig -Encoding UTF8
        Write-Host "SSH config created at: $sshConfig"
        Write-Host "Update with your actual pod details after deployment"
        Write-Host "Then connect with: ssh runpod"
    }
    
    Write-Host ""
    Write-Host "=========================================="
    Write-Host "SSH Setup Ready!"
    Write-Host "=========================================="
    
} else {
    Write-Host ""
    Write-Host "Error generating SSH key"
    exit 1
}
