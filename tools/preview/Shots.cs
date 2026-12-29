using System.Diagnostics;
using System.Text.Json;

namespace NeuralNetworkLab.Preview;

/// <summary>Uses the app in headless Edge as a person would, checks the result and saves a picture of each page.</summary>
internal static class Shots
{
    private const string Browser = @"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe";

    private sealed record Shot(string Name, string Path, Func<Page, Task> Use);

    private static readonly Shot[] All =
    [
        new("lab", "/", async p => { await p.Click("▶ Run"); await p.WaitForText("Solved", 30); await p.Click("⏸ Pause"); }),
        new("lab-classes", "/", async p =>
        {
            await p.Select("Problem", "Blobs"); await p.Select("Classes", "2"); await p.Select("Speed", "3"); await p.Click("▶ Run");
            await p.WaitForText("Solved", 30); await p.Click("⏸ Pause"); await p.Eval("document.querySelectorAll('.nd-neuron')[2].dispatchEvent(new MouseEvent('click', {bubbles: true}))");
            await p.WaitForText("Hidden layer 1, neuron 3", 5);
        }),
        new("lab-curve", "/", async p =>
        {
            await p.Select("Problem", "Sine"); await p.Select("Speed", "3"); await p.Click("▶ Run"); await p.WaitForText("Solved", 40); await p.Click("Keep run");
            await p.Select("Learning rate", "3"); await p.Click("↺ Reset"); await p.Click("▶ Run"); await Task.Delay(2500); await p.Click("⏸ Pause");
        }),
        new("lab-table", "/", async p => { await p.Select("Problem", "Table"); await p.Select("Speed", "4"); await p.Click("▶ Run"); await Task.Delay(3000); await p.Click("⏸ Pause"); }),
        new("lab-gate", "/", async p => { await p.Select("Problem", "GateXor"); await p.Select("Learning rate", "7"); await p.Select("Speed", "4"); await p.Click("▶ Run"); await p.WaitForText("Solved", 30); await p.Click("⏸ Pause"); }),
        new("steps", "/steps", async p => { await p.Click("Use a tiny network"); await p.Click("Next: loss"); await p.Click("Next: backward"); }),
        new("steps-update", "/steps", async p => { await p.Click("Use a tiny network"); for (var i = 0; i < 3; i++) { await p.Eval("[...document.querySelectorAll('.st-stage')].at(-1).click()"); } await p.WaitForText("Loss after", 5); }),
        new("digits", "/digits", async p =>
        {
            await p.WaitForText("Draw a digit", 20); await p.Click("▶ Run");
            await p.Wait("parseFloat(document.querySelectorAll('.nl-stat b')[3].innerText) > 92", 60, "93% on the test digits"); await p.Click("⏸ Pause");
            await p.Draw(".dp", [(70, 60), (150, 60), (130, 110), (105, 185)]);
            await p.Wait("document.querySelector('.dg-guess .nl-stat b').innerText == '7'", 5, "a drawn 7 to be recognised");
        }),
        new("gpt", "/gpt", async p =>
        {
            await p.Click("▶ Run"); await p.Wait("+document.querySelector('.nl-stat b').innerText.replace(/\\D/g, '') >= 1500", 90, "1,500 steps"); await p.Click("⏸ Pause");
            await p.Eval("(() => { const t = document.querySelector(\"input[aria-label=Temperature]\"); t.value = 0; t.dispatchEvent(new Event(\"input\", { bubbles: true })); })()"); await p.Type("Message", "what does a cat say?"); await p.Click("Send"); await p.WaitForText("meow", 15);
        }),
        new("lessons", "/lessons", _ => Task.CompletedTask),
        new("lesson", "/lessons", async p => { await p.Eval("document.querySelectorAll('.ls-card')[1].click()"); await p.WaitForText("Step 1 of 3", 10); await p.Select("Speed", "3"); await p.Click("▶ Run"); await p.WaitForText("What you're seeing", 20); await p.Click("⏸ Pause"); }),
        new("concepts", "/concepts", _ => Task.CompletedTask),
        new("settings", "/settings", _ => Task.CompletedTask)
    ];

    public static async Task<int> RunAsync(string address, int browserPort, string folder, ISet<string> options)
    {
        Directory.CreateDirectory(folder);
        var dark = options.Remove("dark");
        var profile = Path.Combine(Path.GetTempPath(), "neuralnetworklab-preview", $"browser-{browserPort}");
        using var browser = Process.Start(new ProcessStartInfo(Browser)
        {
            ArgumentList = { "--headless=new", $"--remote-debugging-port={browserPort}", $"--user-data-dir={profile}", "--no-first-run", "--window-size=1500,950", "about:blank" }
        })!;
        var failures = 0;
        try
        {
            await using var cdp = await Cdp.ConnectAsync(browserPort, TimeSpan.FromSeconds(30));
            var page = new Page(cdp, address);
            await cdp.SendAsync("Emulation.setEmulatedMedia", new { features = new[] { new { name = "prefers-color-scheme", value = dark ? "dark" : "light" } } });
            foreach (var shot in All.Where(s => options.Count == 0 || options.Contains(s.Name)))
            {
                string result;
                try
                {
                    await page.Open(shot.Path);
                    await shot.Use(page);
                    await Task.Delay(700);
                    result = await page.Eval("document.querySelector('.blazor-error-boundary')?.innerText ?? (document.querySelector('.nl-content').scrollWidth > document.querySelector('.nl-content').clientWidth ? 'wider than the window' : 'ok')") is { } v ? v.ToString() : "?";
                }
                catch (Exception e)
                {
                    result = e.Message;
                }

                failures += result == "ok" ? 0 : 1;
                Console.WriteLine($"{shot.Name,-14}{result}");
                await page.Save(Path.Combine(folder, $"{shot.Name}{(dark ? "-dark" : "")}.png"));
            }
        }
        finally
        {
            browser.Kill(entireProcessTree: true);
        }

        return failures;
    }

    private sealed class Page(Cdp cdp, string address)
    {
        private static string Js(string text) => JsonSerializer.Serialize(text);

        public async Task Open(string path)
        {
            await cdp.SendAsync("Page.navigate", new { url = address + path });
            await Wait("document.querySelector('.nl-page') && document.readyState == 'complete'", 30, path);
            await Task.Delay(500);
        }

        public Task<JsonElement?> Eval(string script) => cdp.EvalAsync(script);

        public Task Wait(string condition, int seconds, string what) => cdp.WaitForAsync(condition, TimeSpan.FromSeconds(seconds), what);

        public Task WaitForText(string text, int seconds) => Wait($"document.body.innerText.includes({Js(text)})", seconds, $"\"{text}\"");

        public async Task Click(string text)
        {
            var button = $"[...document.querySelectorAll('fluent-button, button')].find(b => b.textContent.trim() == {Js(text)} && !b.disabled)";
            await Wait(button, 5, $"the button {text}");
            await Eval($"{button}.click()");
            await Task.Delay(250);
        }

        /// <summary>Chooses from a drop-down by the option's value (its place in the list, except for Problem).</summary>
        public async Task Select(string label, string value)
        {
            var select = $"document.querySelector('select[aria-label={Js(label)}]')";
            await Wait(select, 5, $"the list {label}");
            await Eval($"(() => {{ const s = {select}; s.value = {Js(value)}; s.dispatchEvent(new Event('change', {{ bubbles: true }})); }})()");
            await Task.Delay(400);
        }

        public async Task Type(string label, string text)
        {
            await Eval($"(() => {{ const i = document.querySelector('input[aria-label={Js(label)}]'); i.value = {Js(text)}; i.dispatchEvent(new Event('input', {{ bubbles: true }})); }})()");
            await Task.Delay(300);
        }

        public async Task Draw(string selector, (int X, int Y)[] points)
        {
            var at = (await Eval($"(() => {{ const r = document.querySelector({Js(selector)}).getBoundingClientRect(); return [r.x, r.y]; }})()"))!.Value;
            double left = at[0].GetDouble(), top = at[1].GetDouble();
            Task Mouse(string type, double x, double y) => cdp.SendAsync("Input.dispatchMouseEvent", new { type, x = left + x, y = top + y, button = "left", buttons = 1, clickCount = 1 });
            await Mouse("mousePressed", points[0].X, points[0].Y);
            foreach (var (from, to) in points.Zip(points.Skip(1)))
            {
                for (var i = 1; i <= 8; i++)
                {
                    await Mouse("mouseMoved", from.X + (to.X - from.X) * i / 8.0, from.Y + (to.Y - from.Y) * i / 8.0);
                }
            }

            await Mouse("mouseReleased", points[^1].X, points[^1].Y);
        }

        public async Task Save(string file)
        {
            var picture = await cdp.SendAsync("Page.captureScreenshot", new { format = "png" });
            await File.WriteAllBytesAsync(file, picture.GetProperty("data").GetBytesFromBase64());
        }
    }
}
