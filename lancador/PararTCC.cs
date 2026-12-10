// Encerra o servidor do recomendador (pythonw rodando app_recomendador.py).
using System;
using System.Management;
using System.Windows.Forms;

static class PararTCC
{
    [STAThread]
    static void Main()
    {
        int n = 0;
        var q = new ManagementObjectSearcher(
            "SELECT ProcessId, CommandLine FROM Win32_Process WHERE Name LIKE 'python%'");
        foreach (ManagementObject p in q.Get())
        {
            var cmd = p["CommandLine"] as string;
            if (cmd != null && cmd.Contains("app_recomendador.py"))
            {
                try { p.InvokeMethod("Terminate", null); n++; } catch { }
            }
        }
        MessageBox.Show(n > 0 ? "Servidor do TCC encerrado." : "O servidor não estava rodando.",
            "Parar TCC", MessageBoxButtons.OK, MessageBoxIcon.Information);
    }
}
