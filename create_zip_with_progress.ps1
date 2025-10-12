# Create ZIP file with progress tracking
$sourcePath = "C:\Users\elife\Downloads\archive"
$destinationPath = "C:\Users\elife\Downloads\wikiart.zip"

Write-Host "Starting ZIP creation..." -ForegroundColor Green
Write-Host "Source: $sourcePath" -ForegroundColor Yellow
Write-Host "Destination: $destinationPath" -ForegroundColor Yellow

# Count total files first
Write-Host "`nCounting files..." -ForegroundColor Cyan
$totalFiles = (Get-ChildItem -Path $sourcePath -Recurse -File).Count
Write-Host "Total files to compress: $totalFiles" -ForegroundColor Cyan

# Create ZIP with progress
$processedFiles = 0
$zip = [System.IO.Compression.ZipFile]::Open($destinationPath, [System.IO.Compression.ZipArchiveMode]::Create)

try {
    Get-ChildItem -Path $sourcePath -Recurse -File | ForEach-Object {
        $relativePath = $_.FullName.Substring($sourcePath.Length + 1)
        $entry = $zip.CreateEntry($relativePath)
        
        $entryStream = $entry.Open()
        $fileStream = [System.IO.File]::OpenRead($_.FullName)
        
        $fileStream.CopyTo($entryStream)
        
        $entryStream.Close()
        $fileStream.Close()
        
        $processedFiles++
        $percentage = [math]::Round(($processedFiles / $totalFiles) * 100, 1)
        
        Write-Progress -Activity "Creating ZIP file" -Status "Processing files..." -PercentComplete $percentage -CurrentOperation "File $processedFiles of $totalFiles"
        
        if ($processedFiles % 100 -eq 0) {
            Write-Host "Progress: $processedFiles/$totalFiles files ($percentage%)" -ForegroundColor Green
        }
    }
}
finally {
    $zip.Dispose()
}

Write-Host "`nZIP creation completed!" -ForegroundColor Green
Write-Host "File created: $destinationPath" -ForegroundColor Yellow

# Show file size
$zipSize = (Get-Item $destinationPath).Length
$zipSizeMB = [math]::Round($zipSize / 1MB, 2)
Write-Host "ZIP file size: $zipSizeMB MB" -ForegroundColor Cyan
