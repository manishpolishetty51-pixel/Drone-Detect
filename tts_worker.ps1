# Long-lived offline text-to-speech helper (Windows SAPI). One JSON request per line:
#   {"out": "<wav path>", "ssml": "<base64 utf-8 SSML>"}  ->  replies OK or ERR <message>
Add-Type -AssemblyName System.Speech
$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer
$reader = [Console]::In
[Console]::Out.WriteLine("READY")
[Console]::Out.Flush()
while ($true) {
    $line = $reader.ReadLine()
    if ($null -eq $line) { break }
    try {
        $req = $line | ConvertFrom-Json
        $ssml = [Text.Encoding]::UTF8.GetString([Convert]::FromBase64String($req.ssml))
        $synth.SetOutputToWaveFile($req.out)
        try { $synth.SpeakSsml($ssml) } finally { $synth.SetOutputToNull() }
        [Console]::Out.WriteLine("OK")
    } catch {
        $msg = $_.Exception.Message -replace "[\r\n]+", " "
        [Console]::Out.WriteLine("ERR " + $msg)
    }
    [Console]::Out.Flush()
}
