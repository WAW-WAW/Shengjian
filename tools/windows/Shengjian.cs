using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.IO.Compression;
using System.Linq;
using System.Net;
using System.Reflection;
using System.Security.Cryptography;
using System.Text;
using System.Threading;
using System.Windows.Forms;

internal static class Shengjian
{
    const string PythonUrl = "https://github.com/astral-sh/python-build-standalone/releases/download/20261201/cpython-3.12.16%2B20261201-x86_64-pc-windows-msvc-install_only_stripped.tar.gz";
    const string PythonHash = "952f83b16f7e8023bac5e1c48dba9e4c1b9a14d63341eb5433c05869093acb97";
    const int PythonBytes = 22379892;
    const int DefaultPort = 17880;

    static string Hash(Stream stream)
    {
        using (var algo = SHA256.Create()) return BitConverter.ToString(algo.ComputeHash(stream)).Replace("-", "").ToLowerInvariant();
    }

    static string HashFile(string path) { using (var f = File.OpenRead(path)) return Hash(f); }
    static string HashString(string s) { using (var m = new MemoryStream(Encoding.UTF8.GetBytes(s))) return Hash(m); }

    // Windows CommandLineToArgvW quoting, including trailing backslashes and quotes.
    internal static string Quote(string value)
    {
        var s = new StringBuilder("\"");
        int backslashes = 0;
        foreach (char c in value) {
            if (c == '\\') { backslashes++; continue; }
            if (c == '"') { s.Append('\\', 2 * backslashes + 1); s.Append(c); }
            else { s.Append('\\', backslashes); s.Append(c); }
            backslashes = 0;
        }
        return s.Append('\\', backslashes * 2).Append('"').ToString();
    }

    static int Run(string exe, params string[] args)
    {
        var info = new ProcessStartInfo(exe, string.Join(" ", args.Select(Quote))) { UseShellExecute = false };
        using (var p = Process.Start(info)) { p.WaitForExit(); return p.ExitCode; }
    }

    static bool HasCppRuntime()
    {
        return new[]{"msvcp140.dll", "vcruntime140_1.dll"}.All(
            name => File.Exists(Path.Combine(Environment.SystemDirectory, name)));
    }

    static void EnsureCppRuntime(string home)
    {
        if (HasCppRuntime()) return;
        Console.WriteLine("正在准备 Microsoft Visual C++ 运行库，Windows 可能会请求安装确认。");
        string folder = Directory.CreateDirectory(Path.Combine(home, "downloads")).FullName;
        string path = Path.Combine(folder, "vc_redist.x64.exe");
        ServicePointManager.SecurityProtocol |= SecurityProtocolType.Tls12;
        using (var client = new WebClient()) client.DownloadFile("https://aka.ms/vc14/vc_redist.x64.exe", path);
        Environment.SetEnvironmentVariable("SHENGJIAN_VC_REDIST", path);
        string powershell = Path.Combine(Environment.SystemDirectory, @"WindowsPowerShell\v1.0\powershell.exe");
        string verify = "$s=Get-AuthenticodeSignature -LiteralPath $env:SHENGJIAN_VC_REDIST; " +
            "if ($s.Status -ne 'Valid' -or $s.SignerCertificate.GetNameInfo('SimpleName',$false) -ne 'Microsoft Corporation') {exit 1}";
        if (Run(powershell, "-NoProfile", "-NonInteractive", "-Command", verify) != 0)
            throw new IOException("Microsoft 运行库签名校验失败。");
        var setup = new ProcessStartInfo(path, "/install /passive /norestart") { UseShellExecute = true };
        using (var proc = Process.Start(setup)) {
            proc.WaitForExit();
            if (proc.ExitCode == 3010) throw new IOException("Microsoft 运行库安装完成，请重启 Windows 后再打开声间。");
            if ((proc.ExitCode != 0 && proc.ExitCode != 1638) || !HasCppRuntime())
                throw new IOException("Microsoft 运行库未安装完成。请重新打开并允许其安装。");
        }
    }

    static void DownloadPython(string target)
    {
        if (File.Exists(target) && new FileInfo(target).Length == PythonBytes && HashFile(target) == PythonHash) return;
        string partial = target + ".partial";
        ServicePointManager.SecurityProtocol |= SecurityProtocolType.Tls12;
        using (var dst = new FileStream(partial, FileMode.OpenOrCreate, FileAccess.ReadWrite, FileShare.None)) {
            if (dst.Length > PythonBytes) dst.SetLength(0);
            int failures = 0;
            while (dst.Length < PythonBytes) {
                long first = dst.Length, last = Math.Min(first + 1024 * 1024 - 1, PythonBytes - 1);
                try {
                    var req = (HttpWebRequest)WebRequest.Create(PythonUrl);
                    req.UserAgent = "Shengjian-Windows/1";
                    req.Timeout = 60000; req.ReadWriteTimeout = 45000; req.AddRange(first, last);
                    using (var resp = (HttpWebResponse)req.GetResponse()) {
                        if (resp.StatusCode == HttpStatusCode.PartialContent) {
                            string range = "bytes " + first + "-" + last + "/" + PythonBytes;
                            if (resp.Headers["Content-Range"] != range) throw new IOException("Python 下载范围不匹配。");
                        } else if (resp.StatusCode == HttpStatusCode.OK) {
                            dst.SetLength(0); first = 0; last = PythonBytes - 1;
                        } else { throw new IOException("Python 下载失败。"); }
                        dst.Position = first;
                        using (var input = resp.GetResponseStream()) {
                            var buf = new byte[65536];
                            while (dst.Position <= last) {
                                int n = input.Read(buf, 0, (int)Math.Min(buf.Length, last + 1 - dst.Position));
                                if (n == 0) throw new EndOfStreamException();
                                dst.Write(buf, 0, n);
                            }
                        }
                    }
                    dst.Flush();
                    failures = 0;
                    Console.Write("\rPython {0,3}%", dst.Length * 100 / PythonBytes);
                } catch (Exception ex) {
                    if (!(ex is WebException || ex is IOException) || ++failures >= 4) throw;
                    Thread.Sleep(800 * failures);
                }
            }
        }
        Console.WriteLine();
        if (HashFile(partial) != PythonHash) {
            File.Delete(partial);
            throw new IOException("Python 文件校验失败。请重新打开以重试。");
        }
        if (File.Exists(target)) File.Replace(partial, target, null); else File.Move(partial, target);
    }

    static string Python(string home, string app)
    {
        string key = HashString(PythonHash + HashFile(Path.Combine(app, "requirements.txt"))
                               + HashFile(Path.Combine(app, "tools", "torch-wheel.json"))
                               + HashFile(Path.Combine(app, "tools", "windows-packages.json"))).Substring(0, 16);
        string dest = Path.Combine(home, "runtime", key);
        string python = Path.Combine(dest, "python", "python.exe");
        if (File.Exists(python) && File.Exists(Path.Combine(dest, ".extracted"))) return python;
        string downloads = Directory.CreateDirectory(Path.Combine(home, "downloads")).FullName;
        string archive = Path.Combine(downloads, "python-3.12.16.tgz");
        Console.WriteLine("正在准备专用 Python 运行环境…");
        DownloadPython(archive);
        Directory.CreateDirectory(dest);
        string tar = Path.Combine(Environment.SystemDirectory, "tar.exe");
        if (!File.Exists(tar)) throw new IOException("当前 Windows 缺少系统解包工具 tar.exe，请更新 Windows 后重试。");
        if (Run(tar, "-xzf", archive, "-C", dest) != 0 || !File.Exists(python))
            throw new IOException("解压 Python 失败。请检查目录权限和磁盘空间后重试。");
        File.WriteAllText(Path.Combine(dest, ".extracted"), PythonHash);
        return python;
    }

    static string ProgramFiles(string home)
    {
        using (var payload = Assembly.GetExecutingAssembly().GetManifestResourceStream("Shengjian.source.zip")) {
            if (payload == null) throw new IOException("启动器缺少工作台资源。请下载完整的 Shengjian.exe。");
            string version = Hash(payload).Substring(0, 20);
            payload.Position = 0;
            string dest = Path.Combine(home, "app", version);
            Directory.CreateDirectory(dest);
            using (var zip = new ZipArchive(payload, ZipArchiveMode.Read)) {
                foreach (var entry in zip.Entries) {
                    if (entry.Name.Length == 0) continue;
                    string path = Path.GetFullPath(Path.Combine(dest, entry.FullName));
                    if (!path.StartsWith(dest + Path.DirectorySeparatorChar, StringComparison.OrdinalIgnoreCase))
                        throw new InvalidDataException("无效的程序包路径。");
                    using (var input = entry.Open()) {
                        if (File.Exists(path) && new FileInfo(path).Length == entry.Length && HashFile(path) == Hash(input)) continue;
                    }
                    Directory.CreateDirectory(Path.GetDirectoryName(path));
                    using (var input = entry.Open())
                    using (var output = File.Create(path + ".new")) { input.CopyTo(output); }
                    if (File.Exists(path)) File.Replace(path + ".new", path, null);
                    else File.Move(path + ".new", path);
                }
            }
            return dest;
        }
    }

    static bool Reopen(string data, int port)
    {
        string name = @"Local\Shengjian-Open-" + HashString(data.ToLowerInvariant()) + "-" + port + "-gpu";
        try { using (var evt = EventWaitHandle.OpenExisting(name)) { return evt.Set(); } }
        catch (WaitHandleCannotBeOpenedException) { return false; }
    }

    static void WriteGuide(string home, string app)
    {
        string web = Path.Combine(app, "app", "studio", "studio_web");
        string html = File.ReadAllText(Path.Combine(web, "guide.html")).Replace(
            "<link rel=\"stylesheet\" href=\"guide.css\">",
            "<style>" + File.ReadAllText(Path.Combine(web, "guide.css")) + "</style>");
        string dest = Path.Combine(home, "使用说明.html");
        if (File.Exists(dest) && File.ReadAllText(dest) == html) return;
        File.WriteAllText(dest + ".new", html, new UTF8Encoding(false));
        if (File.Exists(dest)) File.Replace(dest + ".new", dest, null); else File.Move(dest + ".new", dest);
    }

    static void DesktopShortcut(string home, string source, string library, int port)
    {
        try {
            string desktop = Environment.GetFolderPath(Environment.SpecialFolder.DesktopDirectory);
            if (!Directory.Exists(desktop)) throw new IOException("桌面目录不可用");
            string exe = Assembly.GetExecutingAssembly().Location;
            var args = new List<string> { "--home", home };
            if (source != null) args.AddRange(new[] { "--source", source });
            if (library != null) args.AddRange(new[] { "--data-dir", library });
            if (port != DefaultPort) args.AddRange(new[] { "--port", port.ToString() });
            string arguments = string.Join(" ", args.Select(Quote));
            Type type = Type.GetTypeFromProgID("WScript.Shell", true);
            object shell = Activator.CreateInstance(type);
            foreach (string name in new[] { "声间工作台.lnk", "声间 GPU 工作台.lnk" }) {
                string path = Path.Combine(desktop, name);
                object link = type.InvokeMember("CreateShortcut", BindingFlags.InvokeMethod, null, shell, new object[]{path});
                Type t = link.GetType();
                if (File.Exists(path)) {
                    string target = (string)t.InvokeMember("TargetPath", BindingFlags.GetProperty, null, link, null);
                    string oldArgs = (string)t.InvokeMember("Arguments", BindingFlags.GetProperty, null, link, null);
                    if (string.Equals(target, exe, StringComparison.OrdinalIgnoreCase) && oldArgs == arguments) return;
                    continue;
                }
                t.InvokeMember("TargetPath", BindingFlags.SetProperty, null, link, new object[]{exe});
                t.InvokeMember("WorkingDirectory", BindingFlags.SetProperty, null, link, new object[]{Path.GetDirectoryName(exe)});
                t.InvokeMember("Arguments", BindingFlags.SetProperty, null, link, new object[]{arguments});
                t.InvokeMember("Description", BindingFlags.SetProperty, null, link, new object[]{"声间 · 本地 GPU 声音工作室"});
                t.InvokeMember("Save", BindingFlags.InvokeMethod, null, link, null);
                Console.WriteLine("已创建桌面快捷方式：" + Path.GetFileNameWithoutExtension(name));
                return;
            }
        } catch (Exception) { /* Desktop policies can disallow shell shortcuts. */ }
        Console.WriteLine("可直接双击 Shengjian.exe 打开工作台。");
    }

    static int Start(string[] args)
    {
        Console.OutputEncoding = new UTF8Encoding(false);
        string home = Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "Shengjian-GPU"), data = null, source = null;
        bool check = false, prepare = false, headless = false, shortcut = false;
        int port = DefaultPort;
        for (int i = 0; i < args.Length; i++) {
            switch (args[i]) {
                case "--home": home = args[++i]; break;
                case "--data-dir": data = args[++i]; break;
                case "--port": port = int.Parse(args[++i]); break;
                case "--source": source = Path.GetFullPath(args[++i]); break;
                case "--no-browser": headless = true; break;
                case "--check-gpu": check = true; break;
                case "--prepare-only": prepare = true; break;
                case "--desktop-shortcut": shortcut = true; break;
                default: throw new ArgumentException("未知参数 " + args[i]);
            }
        }
        if (port < 1 || port > 65535) throw new ArgumentException("端口无效。");
        home = Path.GetFullPath(home);
        string previous = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "Shengjian-Open", "Studio");
        string requestedLibrary = data == null ? null : Path.GetFullPath(data);
        data = requestedLibrary ?? Path.GetFullPath(Directory.Exists(Path.Combine(previous,"voices")) ? previous : Path.Combine(home,"Data"));
        if (!check && !prepare && !headless && Reopen(data, port)) return 0;
        Console.WriteLine("声间 · Windows 本地声音工作室\n正在检查 NVIDIA GPU…");
        var cards = Gpu.Visible();
        foreach (var card in cards) Console.WriteLine("{0} · 当前可用显存 {1:F1} GiB", card.Name, card.Free / 1073741824.0);
        if (check) return 0;
        Directory.CreateDirectory(home);
        string scratch = Directory.CreateDirectory(Path.Combine(home, "temp")).FullName;
        Environment.SetEnvironmentVariable("TEMP", scratch);
        Environment.SetEnvironmentVariable("TMP", scratch);
        Environment.SetEnvironmentVariable("PYTHONNOUSERSITE", "1");
        Environment.SetEnvironmentVariable("TORCH_HOME", Path.Combine(home, "cache", "torch"));
        Environment.SetEnvironmentVariable("HF_HOME", Path.Combine(home, "cache", "huggingface"));
        Environment.SetEnvironmentVariable("NUMBA_CACHE_DIR", Path.Combine(home, "cache", "numba"));
        Environment.SetEnvironmentVariable("CUDA_CACHE_PATH", Directory.CreateDirectory(Path.Combine(home,"cache","cuda")).FullName);
        string app, python;
        string mutexName = @"Local\Shengjian-Setup-" + HashString(home.ToLowerInvariant());
        using (var mutex = new Mutex(false, mutexName)) {
            bool own = false;
            try {
                try {
                    own = mutex.WaitOne(0);
                    if (!own) { Console.WriteLine("正在等待已打开的安装任务…"); own = mutex.WaitOne(); }
                } catch (AbandonedMutexException) { own = true; }
                if (!prepare && !headless && Reopen(data, port)) return 0;
                EnsureCppRuntime(home);
                app = source ?? ProgramFiles(home);
                WriteGuide(home, app);
                python = Python(home, app);
                int code = -1;
                foreach (var card in cards) {
                    Environment.SetEnvironmentVariable("CUDA_VISIBLE_DEVICES", card.Id);
                    code = Run(python, "-I", "-B", "-X", "utf8", "-u", Path.Combine(app, "tools", "prepare_runtime.py"),
                               "--home", home, "--device", card.Id);
                    if (code == 0) break;
                    if (code != 23) throw new InvalidOperationException("准备未完成。请查看上方原因，重新打开可以继续。");
                }
                if (code != 0) throw new InvalidOperationException("可见显卡未通过实际 GPU 检查。请检查驱动、显存和上方错误。");
                if (shortcut || (!headless && !prepare)) DesktopShortcut(home, source, requestedLibrary, port);
            } finally { if (own) mutex.ReleaseMutex(); }
        }
        if (prepare) { Console.WriteLine("安装完成。再次双击即可打开工作台。"); return 0; }
        if (!headless && Reopen(data, port)) return 0;
        var runtimeArgs = new List<string> { "-I","-B","-X","utf8","-u", Path.Combine(app,"app","launcher.py"),
            "--models",Path.Combine(home,"models"),"--data-dir",data,"--port",port.ToString() };
        if (headless) runtimeArgs.Add("--no-browser");
        return Run(python, runtimeArgs.ToArray());
    }

    [STAThread]
    public static int Main(string[] args)
    {
        try { return Start(args); }
        catch (Exception ex) {
            string reason = "声间已停止。\n" + ex.Message;
            Console.Error.WriteLine(reason);
            if (Environment.UserInteractive && !Console.IsOutputRedirected && !args.Contains("--no-browser") && !args.Contains("--check-gpu") && !args.Contains("--prepare-only"))
                MessageBox.Show(reason, "声间", MessageBoxButtons.OK, MessageBoxIcon.Information);
            return 1;
        }
    }
}
