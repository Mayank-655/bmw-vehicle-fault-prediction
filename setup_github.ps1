# PowerShell script to setup GitHub repository
# Run this script to initialize git and prepare for GitHub upload

Write-Host "🚗 BMW Vehicle Fault Prediction - GitHub Setup" -ForegroundColor Cyan
Write-Host "==============================================" -ForegroundColor Cyan
Write-Host ""

# Check if git is initialized
if (Test-Path .git) {
    Write-Host "✅ Git repository already initialized" -ForegroundColor Green
}
else {
    Write-Host "📦 Initializing git repository..." -ForegroundColor Yellow
    git init
    Write-Host "✅ Git repository initialized" -ForegroundColor Green
}

# Check if remote exists
$remote = git remote -v
if ($remote) {
    Write-Host "✅ Remote repository already configured" -ForegroundColor Green
    Write-Host "   Remote: $remote" -ForegroundColor Gray
} else {
    Write-Host ""
    Write-Host "⚠️  No remote repository configured" -ForegroundColor Yellow
    Write-Host "   After creating GitHub repository, run:" -ForegroundColor Yellow
    Write-Host "   git remote add origin https://github.com/YOUR_USERNAME/bmw-vehicle-fault-prediction.git" -ForegroundColor Cyan
}

Write-Host ""
Write-Host "📋 Checking project files..." -ForegroundColor Yellow

# Check important files
$files = @(
    "README.md",
    "requirements.txt",
    "Dockerfile",
    "LICENSE",
    "api/main.py"
)

$missing = @()
foreach ($file in $files) {
    if (Test-Path $file) {
        Write-Host "   ✅ $file" -ForegroundColor Green
    } else {
        Write-Host "   ❌ $file (MISSING)" -ForegroundColor Red
        $missing += $file
    }
}

if ($missing.Count -gt 0) {
    Write-Host ""
    Write-Host "⚠️  Some files are missing. Please check before uploading." -ForegroundColor Yellow
} else {
    Write-Host ""
    Write-Host "✅ All essential files present!" -ForegroundColor Green
}

Write-Host ""
Write-Host "📊 Project Statistics:" -ForegroundColor Yellow

# Count files
$pyFiles = (Get-ChildItem -Recurse -Filter "*.py" | Measure-Object).Count
$mdFiles = (Get-ChildItem -Recurse -Filter "*.md" | Measure-Object).Count
$totalFiles = (Get-ChildItem -Recurse -File | Measure-Object).Count

Write-Host "   Python files: $pyFiles" -ForegroundColor Cyan
Write-Host "   Documentation files: $mdFiles" -ForegroundColor Cyan
Write-Host "   Total files: $totalFiles" -ForegroundColor Cyan

Write-Host ""
Write-Host "🎯 Next Steps:" -ForegroundColor Yellow
Write-Host "   1. Review and commit your changes:" -ForegroundColor White
Write-Host "      git add ." -ForegroundColor Cyan
Write-Host "      git commit -m 'Initial commit: BMW Vehicle Fault Prediction System'" -ForegroundColor Cyan
Write-Host ""
Write-Host "   2. Create GitHub repository:" -ForegroundColor White
Write-Host "      - Go to https://github.com/new" -ForegroundColor Cyan
Write-Host "      - Name: bmw-vehicle-fault-prediction" -ForegroundColor Cyan
Write-Host "      - Description: 🚗 Real-time vehicle fault prediction using machine learning" -ForegroundColor Cyan
Write-Host "      - Visibility: Public" -ForegroundColor Cyan
Write-Host ""
Write-Host "   3. Connect and push:" -ForegroundColor White
Write-Host "      git remote add origin https://github.com/YOUR_USERNAME/bmw-vehicle-fault-prediction.git" -ForegroundColor Cyan
Write-Host "      git branch -M main" -ForegroundColor Cyan
Write-Host "      git push -u origin main" -ForegroundColor Cyan
Write-Host ""
Write-Host "📚 See GITHUB_SETUP.md for detailed instructions" -ForegroundColor Yellow
Write-Host ""

