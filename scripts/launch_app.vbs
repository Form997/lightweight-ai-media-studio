' Silent Windows Desktop App Launcher for Lightweight Multimodal Studio
' Starts the offline server with no console window and opens a standalone App Window.
Option Explicit

Dim fso, shell, scriptDir, repoRoot, venvPy, cmd, url, browserExe, i, http, ready
Set fso = CreateObject("Scripting.FileSystemObject")
Set shell = CreateObject("WScript.Shell")

scriptDir = fso.GetParentFolderName(WScript.ScriptFullName)
repoRoot = fso.GetParentFolderName(scriptDir)
venvPy = repoRoot & "\.venv\Scripts\pythonw.exe"
If Not fso.FileExists(venvPy) Then
    venvPy = repoRoot & "\.venv\Scripts\python.exe"
End If

url = "http://127.0.0.1:8765/"

' Check if server is already running
Function IsServerReady(checkUrl)
    On Error Resume Next
    Dim req
    Set req = CreateObject("MSXML2.XMLHTTP")
    req.Open "GET", checkUrl & "api/health", False
    req.Send
    If Err.Number = 0 And req.Status = 200 Then
        IsServerReady = True
    Else
        IsServerReady = False
    End If
    On Error GoTo 0
End Function

If Not IsServerReady(url) Then
    shell.CurrentDirectory = repoRoot
    cmd = """" & venvPy & """ -m studio.cli serve --host 127.0.0.1 --port 8765 --no-open"
    shell.Run cmd, 0, False
    ready = False
    For i = 1 To 40
        WScript.Sleep 300
        If IsServerReady(url) Then
            ready = True
            Exit For
        End If
    Next
End If

' Prefer Microsoft Edge or Google Chrome in standalone --app= mode (no browser address bar)
Dim candidates(3)
candidates(0) = "C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
candidates(1) = "C:\Program Files\Microsoft\Edge\Application\msedge.exe"
candidates(2) = "C:\Program Files\Google\Chrome\Application\chrome.exe"
candidates(3) = "C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"

browserExe = ""
For i = 0 To 3
    If fso.FileExists(candidates(i)) Then
        browserExe = candidates(i)
        Exit For
    End If
Next

If browserExe <> "" Then
    shell.Run """" & browserExe & """ --app=" & url & " --window-size=1280,820", 1, False
Else
    shell.Run url, 1, False
End If
