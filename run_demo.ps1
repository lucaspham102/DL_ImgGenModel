param(
    [int]$Port = 7860,
    [switch]$Share,
    [string]$HostAddress = "127.0.0.1"
)

$ErrorActionPreference = "Stop"

Write-Host "==================================================================" -ForegroundColor Cyan
Write-Host "  CelebA 64x64 Generative Models Demo (RTX 5060 Ti Multi-User)" -ForegroundColor Cyan
Write-Host "==================================================================" -ForegroundColor Cyan

if ($Share) {
    Write-Host "[Mode] Gradio Public Share (--host 0.0.0.0 --port $Port --share)" -ForegroundColor Yellow
    Write-Host "  1) Sau khi app khoi dong, copy link 'https://xxxx.gradio.live' tren man hinh."
    Write-Host "  2) Mo terminal khac va chay lenh tao QR Code cho slide:"
    Write-Host "     py -3.14 scripts/make_qr.py --url `"https://xxxx.gradio.live`" --out outputs/demo_qr.png" -ForegroundColor Green
    Write-Host ""
    py -3.14 app.py --host 0.0.0.0 --port $Port --share
}
else {
    Write-Host "[Mode] Local + Cloudflare Tunnel (Khuyen nghi khi thuyet trinh)" -ForegroundColor Yellow
    Write-Host "  - Local URL : http://$HostAddress`:$Port"
    Write-Host "  - Mo terminal thu 2 va chay Cloudflare Tunnel:"
    Write-Host "      cloudflared tunnel --url http://127.0.0.1:$Port" -ForegroundColor Green
    Write-Host "  - Sau do copy link 'https://xxxx.trycloudflare.com' va tao QR Code:"
    Write-Host "      py -3.14 scripts/make_qr.py --url `"https://xxxx.trycloudflare.com`" --out outputs/demo_qr.png" -ForegroundColor Green
    Write-Host ""
    py -3.14 app.py --host $HostAddress --port $Port
}
