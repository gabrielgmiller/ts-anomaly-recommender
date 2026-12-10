// Lançador do recomendador (gm): sobe app_recomendador.py em segundo plano
// (se ainda não estiver rodando) e abre http://127.0.0.1:8765 no navegador.
// Compilar: lancador\compilar.bat
using System;
using System.Diagnostics;
using System.IO;
using System.Net.Sockets;
using System.Threading;
using System.Windows.Forms;

static class AbrirTCC
{
    const string Projeto = @"C:\Users\Gabri\Desktop\UFOP\TCC\Projeto COMPLETO\tcc";
    const int Porta = 8765;
    const string Url = "http://127.0.0.1:8765";

    static bool PortaAberta()
    {
        try
        {
            using (var c = new TcpClient())
            {
                var r = c.BeginConnect("127.0.0.1", Porta, null, null);
                bool ok = r.AsyncWaitHandle.WaitOne(300) && c.Connected;
                if (ok) c.EndConnect(r);
                return ok;
            }
        }
        catch { return false; }
    }

    [STAThread]
    static void Main()
    {
        if (!PortaAberta())
        {
            string py = Path.Combine(Projeto, @".venv\Scripts\python.exe");
            if (!File.Exists(py))
            {
                MessageBox.Show("Não achei o Python do projeto em:\n" + py, "Abrir TCC",
                    MessageBoxButtons.OK, MessageBoxIcon.Error);
                return;
            }
            var psi = new ProcessStartInfo(py, "app_recomendador.py --sem-navegador")
            {
                WorkingDirectory = Projeto,
                UseShellExecute = false,
                CreateNoWindow = true,
            };
            Process.Start(psi);

            // espera o servidor subir (carregar a base pode levar alguns segundos)
            var limite = DateTime.Now.AddSeconds(60);
            while (!PortaAberta())
            {
                if (DateTime.Now > limite)
                {
                    MessageBox.Show("O servidor não respondeu em 60 s.\nRode manualmente:\n" +
                        "python app_recomendador.py", "Abrir TCC",
                        MessageBoxButtons.OK, MessageBoxIcon.Warning);
                    return;
                }
                Thread.Sleep(300);
            }
        }
        Process.Start(new ProcessStartInfo(Url) { UseShellExecute = true });
    }
}

