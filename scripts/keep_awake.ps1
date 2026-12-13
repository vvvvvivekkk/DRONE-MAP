# Keeps Windows from going to sleep for N hours (default 5), the way
# `caffeinate` does on a Mac. The screen may still turn off; the computer
# (and training) keeps running. Closing this window ends it early.
param([double]$Hours = 5)

Add-Type -Namespace Win32 -Name Power -MemberDefinition @"
[System.Runtime.InteropServices.DllImport("kernel32.dll")]
public static extern uint SetThreadExecutionState(uint esFlags);
"@

$ES_CONTINUOUS      = [uint32]"0x80000000"
$ES_SYSTEM_REQUIRED = [uint32]"0x00000001"

$until = (Get-Date).AddHours($Hours)
$Host.UI.RawUI.WindowTitle = "Keep awake until $($until.ToString('HH:mm'))"
Write-Host "Keeping this computer awake until $($until.ToString('HH:mm')) ($Hours h)." -ForegroundColor Green
Write-Host "Leave this window open. Do NOT close the laptop lid (that can still force sleep)."

while ((Get-Date) -lt $until) {
    # Re-assert every minute in case another app resets it.
    [Win32.Power]::SetThreadExecutionState($ES_CONTINUOUS -bor $ES_SYSTEM_REQUIRED) | Out-Null
    $left = $until - (Get-Date)
    Write-Host ("`r  {0:hh\:mm} left   " -f $left) -NoNewline
    Start-Sleep -Seconds 60
}
[Win32.Power]::SetThreadExecutionState($ES_CONTINUOUS) | Out-Null
Write-Host "`nDone - normal sleep settings are back."
