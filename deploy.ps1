# ============================================================
# NEURAL ENGINE 3B & UI: Double-Launch Deployment Script
# Orchestrates API (Reasoning) and Frontend (Dashboard)
# ============================================================

# 1. Project Configuration
$PROJECT_ID = (gcloud config get-value project)
$REGION = "us-central1"

if (-not $PROJECT_ID) {
    Write-Error "GCloud Project ID not detected. Run 'gcloud config set project [ID]' first."
    exit
}

Write-Host "🚀 INITIALIZING DOUBLE-LAUNCH SEQUENCE (Project: $PROJECT_ID)..." -ForegroundColor Cyan

# --- STEP 1: DEPLOY BACKEND (3B Reasoning Engine) ---
Write-Host "`n🧠 [1/2] Deploying Reasoning Engine..." -ForegroundColor Yellow
$BACKEND_IMAGE = "gcr.io/$PROJECT_ID/neural-engine-api"
docker build -t $BACKEND_IMAGE .
docker push $BACKEND_IMAGE

gcloud run deploy neural-engine-api `
    --image $BACKEND_IMAGE `
    --platform managed `
    --region $REGION `
    --memory 16Gi `
    --cpu 4 `
    --allow-unauthenticated

$BACKEND_URL = (gcloud run services describe neural-engine-api --region $REGION --format='value(status.url)')
Write-Host "✅ Reasoning Engine is live at: $BACKEND_URL" -ForegroundColor Green

# --- STEP 2: CONFIGURE FRONTEND ---
Write-Host "`n🏗️ [2/2] Stitching Neural UI to Backend..." -ForegroundColor Yellow
$CONFIG_CONTENT = @"
# Global Neural Configuration
API_BASE = "$BACKEND_URL"
"@
$CONFIG_CONTENT | Out-File -FilePath "config.py" -Encoding utf8

# --- STEP 3: DEPLOY FRONTEND (Neural Dashboard) ---
$FRONTEND_IMAGE = "gcr.io/$PROJECT_ID/neural-engine-ui"
docker build -t $FRONTEND_IMAGE -f Dockerfile.frontend .
docker push $FRONTEND_IMAGE

gcloud run deploy neural-engine-ui `
    --image $FRONTEND_IMAGE `
    --platform managed `
    --region $REGION `
    --memory 1Gi `
    --cpu 1 `
    --allow-unauthenticated

$FRONTEND_URL = (gcloud run services describe neural-engine-ui --region $REGION --format='value(status.url)')

# --- FINAL SUMMARY ---
Write-Host "`n🏁 MISSION COMPLETE: NEURAL ENGINE 3B IS LIVE!" -ForegroundColor Cyan
Write-Host "============================================================"
Write-Host "🧠 Backend API: $BACKEND_URL"
Write-Host "🎨 Neural UI: $FRONTEND_URL (Launch this in your browser!)"
Write-Host "============================================================"
