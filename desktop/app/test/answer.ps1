# answer.ps1 yes|no: wait for the question Ruskin asks in a Windows dialog, print it, and press its button.
param([string]$answer)
Add-Type -ReferencedAssemblies System.Collections @'
using System; using System.Collections.Generic; using System.Runtime.InteropServices; using System.Text;
public static class W {
  delegate bool Each(IntPtr h, IntPtr p);
  [DllImport("user32.dll")] static extern bool EnumWindows(Each f, IntPtr p);
  [DllImport("user32.dll", CharSet = CharSet.Unicode)] static extern int GetClassName(IntPtr h, StringBuilder s, int n);
  [DllImport("user32.dll")] static extern uint GetWindowThreadProcessId(IntPtr h, out uint pid);
  [DllImport("user32.dll")] static extern bool IsWindowVisible(IntPtr h);
  [DllImport("user32.dll")] public static extern bool PostMessage(IntPtr h, uint m, IntPtr w, IntPtr l);
  public static List<IntPtr> Dialogs(uint pid) {
    var found = new List<IntPtr>();
    EnumWindows((h, p) => { uint o; GetWindowThreadProcessId(h, out o); var s = new StringBuilder(64); GetClassName(h, s, 64);
      if (o == pid && s.ToString() == "#32770" && IsWindowVisible(h)) found.Add(h); return true; }, IntPtr.Zero);
    return found;
  }
}
'@
Add-Type -AssemblyName UIAutomationClient, UIAutomationTypes
$end = (Get-Date).AddSeconds(30)
while ((Get-Date) -lt $end) {
  foreach ($p in Get-Process Ruskin -ErrorAction Ignore) {
    foreach ($h in [W]::Dialogs($p.Id)) {
      Start-Sleep -Milliseconds 500
      $all = [Windows.Automation.AutomationElement]::FromHandle($h).FindAll('Descendants', [Windows.Automation.Condition]::TrueCondition)
      ($all | ForEach-Object { $_.Current.Name } | Where-Object { $_ } | Select-Object -Unique) -join ' | '
      $id = [IntPtr]$(if ($answer -eq 'yes') { 1 } else { 2 }) # OK, Cancel
      [void][W]::PostMessage($h, 0x111, $id, [IntPtr]::Zero)   # a message box
      [void][W]::PostMessage($h, 0x466, $id, [IntPtr]::Zero)   # a task dialog
      exit 0
    }
  }
  Start-Sleep -Milliseconds 200
}
Write-Error 'Ruskin asked nothing'; exit 1
