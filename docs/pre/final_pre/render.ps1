param([string]$In, [string]$OutDir, [int]$W = 1600)
$ErrorActionPreference = 'Stop'
$In = (Resolve-Path $In).Path
New-Item -ItemType Directory -Force $OutDir | Out-Null
$OutDir = (Resolve-Path $OutDir).Path
$app = New-Object -ComObject PowerPoint.Application
$pres = $app.Presentations.Open($In, $true, $false, $false)
$h = [int]($W * $pres.PageSetup.SlideHeight / $pres.PageSetup.SlideWidth)
foreach ($s in $pres.Slides) {
  $p = Join-Path $OutDir ("slide-{0:d2}.png" -f $s.SlideIndex)
  $s.Export($p, 'PNG', $W, $h)
}
"slides: $($pres.Slides.Count)  size: $($pres.PageSetup.SlideWidth) x $($pres.PageSetup.SlideHeight) pt"
$pres.Close()
$app.Quit()
