using System.Diagnostics;
using System.Text.Json;

namespace NeuralNetworkLab.Preview;

/// <summary>Uses the app in headless Edge as a person would, checks the result and saves a picture of each page.</summary>
internal static class Shots
{
    private const string Browser = @"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe";

    /// <param name="Part">Also saved by itself for the website, as name-part: the card holding this element.</param>
    private sealed record Shot(string Name, string Path, Func<Page, Task> Use, string? Part = null);

    private static readonly Shot[] All =
    [
        new("about-lab", "/", async p => { await p.Eval("(() => { const b = document.querySelector('.nl-about button'), r = b.getBoundingClientRect(); b.dispatchEvent(new MouseEvent('click', { bubbles: true, clientX: r.x + 20, clientY: r.y + 10 })); })()"); await p.WaitForText("What to expect", 5); await p.Select("Problem", "Circles"); await p.Click("▶ Run"); await p.WaitForText("Solved", 30); await p.Click("⏸ Pause"); }),
        new("lab", "/", async p => { await p.Click("▶ Run"); await p.WaitForText("Solved", 30); await p.Click("⏸ Pause"); }, ".nd"),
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
        new("lab-csv", "/", async p =>
        {
            await p.Select("Problem", "Csv"); await p.Select("Speed", "3"); await p.Click("▶ Run"); await p.WaitForText("Solved", 30); await p.Click("⏸ Pause");
            await p.Wait("document.querySelector('.cv-mix td.right')", 5, "the table of mistakes");
        }),
        new("lab-csv-amount", "/", async p =>
        {
            await p.Select("Problem", "Csv"); await p.Select("Answer to learn", "5"); await p.Click("island"); await p.Click("sex"); await p.Select("Speed", "3"); await p.Click("▶ Run");
            await p.Wait("+document.querySelector('.nl-stat b').innerText > 60", 30, "60 epochs"); await p.Click("⏸ Pause"); await p.Click("Use it");
            await p.Wait("document.querySelector('.ui-answer').innerText.startsWith('body_mass_g = ')", 5, "an answer in grams");
        }),
        new("lab-forecast", "/", async p =>
        {
            await p.Select("Problem", "Forecast"); await p.Select("Speed", "3"); await p.Click("▶ Run");
            await p.Wait("+document.querySelector('.nl-stat b').innerText >= 50", 30, "50 epochs"); await p.Click("⏸ Pause"); await p.WaitForText("Next, Dec 2026", 5);
        }, ".sc-plot"),
        new("lab-forecast-bikes", "/", async p =>
        {
            await p.Select("Problem", "Forecast"); await p.Click("Bike hire"); await p.Select("Speed", "3"); await p.Click("▶ Run");
            await p.Wait("+document.querySelector('.nl-stat b').innerText >= 50", 30, "50 epochs"); await p.Click("⏸ Pause"); await p.WaitForText("To say what comes next", 5);
        }),
        new("lab-gate", "/", async p => { await p.Select("Problem", "GateXor"); await p.Select("Learning rate", "7"); await p.Select("Speed", "4"); await p.Click("▶ Run"); await p.WaitForText("Solved", 30); await p.Click("⏸ Pause"); }, ".pv"),
        new("steps", "/steps", async p => { await p.Click("Use a tiny network"); await p.Click("Next: loss"); await p.Click("Next: backward"); }),
        new("steps-update", "/steps", async p => { await p.Click("Use a tiny network"); for (var i = 0; i < 3; i++) { await p.Eval("[...document.querySelectorAll('.st-stage')].at(-1).click()"); } await p.WaitForText("Loss after", 5); }),
        new("sweep", "/sweep", async p =>
        {
            await p.Click("▶ Run"); await p.WaitForText("20 of 20 runs", 30); await p.Wait("document.querySelector('.sw-verdict')", 5, "a verdict");
        }),
        new("sweep-digits", "/sweep", async p =>
        {
            await p.Select("Start from", "1"); await p.Select("Setting to try", "7"); await p.Click("▶ Run");
            await p.WaitForText("20 of 20 runs", 60); await p.Wait("document.querySelector('.sw-verdict')", 5, "a verdict"); await p.Click("Loss");
        }),
        new("compare", "/", async p =>
        {
            await p.Select("Problem", "Spirals"); await p.Click("Save or open"); await p.Type("Experiment name", "One layer");
            await p.Eval("document.querySelector('[aria-label=\"Remove hidden layer 2\"]').click()"); await Task.Delay(400); await p.Click("Save"); await p.WaitForText("Saved One layer", 5);
            await p.Click("+ Hidden layer"); await p.Type("Experiment name", "Two layers"); await p.Click("Save"); await p.WaitForText("Saved Two layers", 5);
            await p.Eval("document.querySelector('.nl-nav a[href=\"/compare\"]').click()"); await p.WaitForText("Second", 10); await p.Choose("First experiment", "One layer"); await p.Choose("Second experiment", "Two layers"); await p.WaitForText("What's different", 5);
            await p.Select("Epochs", "4"); await p.Click("▶ Run"); await p.WaitForText("10 of 10 runs", 60); await p.Wait("document.querySelectorAll('.cp-pictures .pv image').length == 2", 10, "what each learnt");
        }),
        new("compare-forecast", "/", async p =>
        {
            await p.Select("Problem", "Forecast"); await p.Click("Save or open"); await p.Type("Experiment name", "Changes"); await p.Click("Save"); await p.WaitForText("Saved Changes", 5);
            await p.Eval("[...document.querySelectorAll('.nl-check')].find(c => c.innerText.includes('Learn from the changes')).querySelector('input').click()"); await Task.Delay(400);
            await p.Eval("document.querySelector('.nl-nav a[href=\"/compare\"]').click()"); await p.WaitForText("Second", 10);
            await p.Choose("First experiment", "Changes"); await p.Choose("Second experiment", "The Lab now");
            await p.Click("▶ Run"); await p.WaitForText("10 of 10 runs", 60); await p.WaitForText("separate charts", 5);
        }),
        new("digits", "/digits", async p =>
        {
            await p.WaitForText("Draw a digit", 20); await p.Click("▶ Run");
            await p.Wait("parseFloat(document.querySelectorAll('.nl-stat b')[3].innerText) > 92", 60, "93% on the test digits"); await p.Click("⏸ Pause");
            await p.Draw(".dp", [(70, 60), (150, 60), (130, 110), (105, 185)]); await p.Draw(".dp", [(90, 118), (152, 112)]); // with a bar, as in the dataset
            await p.Wait("document.querySelector('.dg-guess .nl-stat b').innerText == '7'", 5, "a drawn 7 to be recognised");
        }, ".dp"),
        new("digits-why", "/digits", async p =>
        {
            await p.WaitForText("Draw a digit", 20); await p.Click("▶ Run"); await p.Wait("+document.querySelectorAll('.nl-stat b')[1].innerText >= 20", 60, "20 epochs"); await p.Click("⏸ Pause");
            await p.Draw(".dp", [(70, 60), (150, 60), (130, 110), (105, 185)]); await p.Draw(".dp", [(90, 118), (152, 112)]);
            await p.WaitForText("What pushed the 7", 5); await p.Eval("document.querySelector('[aria-label=\"Why 1?\"]').click()"); await p.WaitForText("What pushed the 1", 5); // why it lost
            await p.Eval("document.querySelector('[aria-label=\"Why 1?\"]').click()"); await p.WaitForText("What pushed the 7", 5); await p.Eval("document.querySelector('.pp').scrollIntoView()");
        }, ".pp"),
        new("digits-filters", "/digits", async p =>
        {
            await p.WaitForText("Draw a digit", 20); await p.Select("Filters", "3"); await p.Click("▶ Run");
            await p.Wait("+document.querySelectorAll('.nl-stat b')[1].innerText >= 20", 60, "20 epochs"); await p.Click("⏸ Pause");
            await p.Eval("document.querySelector('.dp').scrollIntoView()"); await p.Draw(".dp", [(70, 60), (150, 60), (130, 110), (105, 185)]); await p.Draw(".dp", [(90, 118), (152, 112)]);
            await p.Wait("document.querySelectorAll('.dg-map').length == 16", 5, "a map from each filter"); await p.Eval("document.querySelector('.dg-filters').scrollIntoView({ block: 'end' })");
        }),
        new("digits-dead", "/digits", async p =>
        {
            await p.WaitForText("Draw a digit", 20); await p.Click("▶ Run"); await p.Wait("+document.querySelectorAll('.nl-stat b')[1].innerText >= 40", 60, "40 epochs"); await p.Click("⏸ Pause");
            await p.WaitForText("in use", 5); await p.Eval("document.querySelector('.dg-dead').scrollIntoView({ block: 'end' })");
        }),
        new("digits-own", "/digits", async p =>
        {
            await p.WaitForText("Draw a digit", 20); await p.Click("▶ Run");
            await p.Wait("+document.querySelectorAll('.nl-stat b')[1].innerText >= 20", 60, "20 epochs"); await p.Click("⏸ Pause");
            foreach (var x in new[] { 0, 6, -8 }) // 5s with a tail that curls right round: it takes them for 0s
            {
                await p.Click("Clear");
                await p.Draw(".dp", [(112 + x, 34), (85, 34), (83, 81), .. Enumerable.Range(0, 17).Select(i => (-120 + 20 * i) * Math.PI / 180).Select(a => ((int)(101 + (58 + x) * Math.Cos(a)), (int)(131 + 59 * Math.Sin(a))))]);
                await p.Eval("document.querySelector('[aria-label=\"It\\'s a 5\"]').click()"); await Task.Delay(500);
            }

            for (var i = 0; i < 4; i++) { await p.Click("Epoch"); await Task.Delay(700); }
            await p.WaitForText("3 of 3", 10); await p.Eval("document.querySelector('.dg-own').scrollIntoView({ block: 'end' })");
        }),
        new("digits-fool", "/digits/fool", async p =>
        {
            await p.WaitForText("Change a picture", 20); await p.Click("▶ Run"); await p.Wait("+document.querySelector('.fl-network').innerText.match(/had (\\d+)/)?.[1] >= 20", 60, "20 epochs"); await p.Click("⏸ Pause");
            await p.Eval("(() => { const s = document.querySelector('input[title=\"How much of the change\"]'); s.value = 1.5; s.dispatchEvent(new Event('input', { bubbles: true })); })()");
            await p.WaitForText("150%", 5); await p.Wait("document.querySelector('.fl-fooled') && !document.body.innerText.includes('tried again when')", 10, "the hundred digits"); await Task.Delay(500);
        }),
        new("digits-map", "/digits/map", async p =>
        {
            await p.WaitForText("The map it made", 20); await p.Click("▶ Run");
            await p.Wait("+document.querySelectorAll('.nl-stat b')[0].innerText >= 20", 60, "20 epochs"); await p.Click("⏸ Pause"); await Task.Delay(600);
        }),
        new("digits-map-drawings", "/digits/map", async p =>
        {
            await p.WaitForText("The map it made", 20); await p.Click("▶ Run");
            await p.Wait("+document.querySelectorAll('.nl-stat b')[0].innerText >= 20", 60, "20 epochs"); await p.Click("⏸ Pause");
            await p.Eval("document.querySelector('.dm-columns input[type=checkbox]').click()"); await p.Wait("document.querySelector('.dm-map image')", 5, "the drawings");
            await p.Eval("document.querySelector('.dp').scrollIntoView()"); await p.Draw(".dp", [(70, 60), (150, 60), (130, 110), (105, 185)]); await p.Wait("document.querySelector('.dm-own')", 5, "the drawing's place"); await p.Eval("document.querySelector('.nl-content').scrollTo(0, 0)");
        }),
        new("digits-noise", "/digits/noise", async p =>
        {
            await p.WaitForText("Watch it draw", 20); await p.Click("▶ Run"); await p.Wait("+document.querySelector('.nl-stat b').innerText.replace(/\\D/g, '') >= 6000", 90, "6,000 batches"); await p.Click("⏸ Pause");
            await p.Eval("(() => { const g = document.querySelector('input[title=Go]'); g.value = 30; g.dispatchEvent(new Event('input', { bubbles: true })); })()"); await p.WaitForText("30 of 50", 5);
        }),
        new("play", "/play", async p =>
        {
            await p.Select("Speed", "2"); await p.Click("▶ Run"); await p.Wait("+document.querySelector('.nl-stat b').innerText.replace(/\\D/g, '') >= 1000", 60, "1,000 games"); await p.Click("⏸ Pause");
            await p.Eval("(async () => { for (let i = 0; i < 100 && parseInt(document.querySelector('.pl-caught').innerText) < 98; i++) { [...document.querySelectorAll('fluent-button')].find(b => b.textContent.trim() == 'One game').click(); await new Promise(r => setTimeout(r, 200)); } })()"); // it has its ups and downs
            await p.Wait("parseInt(document.querySelector('.pl-caught').innerText) >= 98", 25, "98% caught");
            await p.Eval("[...document.querySelectorAll('.nl-chip')].find(b => b.textContent.trim() == 'Play without learning').click()"); await p.Wait("/row [4-6]/.test(document.querySelector('.pl-game svg').getAttribute('aria-label'))", 10, "the ball half way down"); await p.Eval("[...document.querySelectorAll('.nl-chip')].find(b => b.textContent.trim() == 'Stop playing').click()");
        }),
        new("remember", "/remember", async p =>
        {
            await p.Eval("document.querySelector('[aria-label=\"Put T on the grid\"]').click()"); await p.Click("Damage it"); await p.Wait("!document.querySelector('.rc-status').innerText.includes('✓')", 5, "some damage");
            await p.Eval("(async () => { for (let i = 0; i < 25; i++) { [...document.querySelectorAll('fluent-button')].find(b => b.textContent.trim() == 'One neuron').click(); await new Promise(r => setTimeout(r, 60)); } })()");
            await p.WaitForText("after 25 turns", 10);
        }),
        new("remember-how", "/remember", async p =>
        {
            await p.Eval("document.querySelector('[aria-label=\"Put T on the grid\"]').click()"); await p.Click("Damage it"); await Task.Delay(500);
            await p.Eval("document.querySelector('.rc-how').scrollIntoView({ block: 'end' })");
        }),
        new("remember-lost", "/remember", async p =>
        {
            foreach (var shape in new[] { "Heart", "H", "Z" }) { await p.Eval($"document.querySelector('[aria-label=\"Remember {shape}\"]').click()"); await Task.Delay(300); }
            await p.WaitForText("Too much alike", 5);
        }),
        new("lab-memory", "/", async p =>
        {
            await p.Select("Problem", "Forecast"); await p.Select("Memory", "2"); await p.Select("Speed", "3"); await p.Click("▶ Run");
            await p.Wait("+document.querySelector('.nl-stat b').innerText >= 50", 30, "50 epochs"); await p.Click("⏸ Pause"); await p.Wait("document.querySelectorAll('.mr-bar').length == 12", 5, "a bar for each value");
        }),
        new("lesson-skips", "/lessons", async p =>
        {
            await p.Eval("document.querySelectorAll('.ls-card')[11].click()"); await p.WaitForText("Step 1 of 3", 10); await p.Select("Speed", "4"); await p.Click("▶ Run"); await p.WaitForText("What you're seeing", 40);
            await p.Click("Next"); await p.WaitForText("Step 2 of 3", 10); await p.Click("▶ Run"); await p.WaitForText("What you're seeing", 40); await p.Click("⏸ Pause");
            await p.Click("Next"); await p.WaitForText("Step 3 of 3", 10);
            await p.Eval("[...document.querySelectorAll('.nl-check')].find(l => l.innerText.includes('Skip connections')).querySelector('input').click()"); await Task.Delay(500);
            await p.Click("▶ Run"); await p.WaitForText("What you're seeing", 60); await p.Click("⏸ Pause");
        }),
        new("lesson-backpropagation", "/lessons", async p => { await p.Eval("document.querySelectorAll('.ls-card')[9].click()"); await p.WaitForText("Step 1 of 5", 10); await p.Click("Next: loss"); await p.Click("Next: backward"); }),
        new("words-untrained", "/words", _ => Task.CompletedTask),
        new("words", "/words", async p =>
        {
            await p.Click("▶ Run"); await p.Wait("+document.querySelector('.nl-stat b').innerText.replace(/\\D/g, '') >= 1000", 30, "1,000 batches"); await p.Click("⏸ Pause");
            await p.Wait("+document.querySelectorAll('.nl-stat b')[1].innerText.split(' ')[0] >= 30", 5, "nearly every word beside its own kind");
        }, ".wm-map"),
        new("words-all", "/words", async p => { await p.Click("100 batches"); await Task.Delay(500); await p.Eval("document.querySelector('.wm-columns input[type=checkbox]').click()"); }),
        new("lesson-words", "/lessons", async p =>
        {
            await p.Eval("[...document.querySelectorAll('.ls-card')].at(-2).click()"); await p.WaitForText("Step 1 of 5", 10); await p.Click("Next"); await p.Click("Next");
            await p.Wait("document.querySelector('select[title^=\"What the sentences\"]')", 5, "the page"); await p.Select("What the sentences use the made-up word wug as. Changing it starts again.", "2"); await p.Select("Speed", "2"); await p.Click("▶ Run"); await Task.Delay(1500); await p.Click("⏸ Pause");
        }),
        new("gpt", "/gpt", async p =>
        {
            await p.Click("▶ Run"); await p.Wait("+document.querySelector('.nl-stat b').innerText.replace(/\\D/g, '') >= 1500", 90, "1,500 steps"); await p.Click("⏸ Pause");
            await p.Eval("(() => { const t = document.querySelector(\"input[aria-label=Temperature]\"); t.value = 0; t.dispatchEvent(new Event(\"input\", { bubbles: true })); })()"); await p.Type("Message", "what does a cat say?"); await p.Click("Send"); await p.WaitForText("meow", 15);
        }, ".gp-inside"),
        new("lessons", "/lessons", _ => Task.CompletedTask),
        new("lesson-picture", "/lessons", async p =>
        {
            await p.Eval("document.querySelectorAll('.ls-card')[0].click()"); await p.WaitForText("Step 1 of 4", 10); await p.Click("▶ Run"); await p.WaitForText("What you're seeing", 30); await p.Click("⏸ Pause");
            await p.Click("Next"); await p.Click("Use it"); await p.Click("Next"); await p.Type("Value for x₁", "0"); await p.Type("Value for x₂", "0"); await p.WaitForText("so blue", 5);
            await p.Type("Value for x₁", "0.8"); await p.WaitForText("so orange", 5); await p.Eval("document.querySelector('.lp-see').open = true");
        }),
        new("lesson-seven", "/lessons", async p =>
        {
            await p.Eval("document.querySelectorAll('.ls-card')[13].click()"); await p.WaitForText("Step 1 of 5", 20); await p.WaitForText("Draw a digit", 20); await p.Click("↺ Reset"); await p.Click("▶ Run");
            await p.Wait("+document.querySelectorAll('.nl-stat b')[1].innerText >= 20", 60, "20 epochs"); await p.Click("⏸ Pause"); await p.Click("Clear");
            await p.Draw(".dp", [(70, 60), (150, 60), (130, 110), (105, 185)]); await p.Draw(".dp", [(90, 118), (152, 112)]); await p.Click("Next"); await p.Click("Next");
            await p.WaitForText("What pushed the 7", 5); await p.Eval("document.querySelector('.lp-see').open = true");
        }),
        new("lesson", "/lessons", async p => { await p.Eval("document.querySelectorAll('.ls-card')[2].click()"); await p.WaitForText("Step 1 of 3", 10); await p.Select("Speed", "3"); await p.Click("▶ Run"); await p.WaitForText("What you're seeing", 20); await p.Click("⏸ Pause"); }),
        new("lab-overfit", "/lessons", async p =>
        {
            await p.Eval("document.querySelectorAll('.ls-card')[7].click()"); await p.WaitForText("Step 1 of 3", 10); await p.Select("Speed", "4"); await p.Click("▶ Run");
            await p.WaitForText("memorising its examples", 40); await p.WaitForText("What you're seeing", 40); await p.Click("⏸ Pause");
        }, ".nl-advice"), // last of the Lab ones: the experiment carries over from shot to shot
        new("concepts", "/concepts", _ => Task.CompletedTask),
        new("activations", "/concepts", async p =>
        {
            await p.Eval("(() => { const s = document.querySelector('.ag .nl-slider'); s.value = -2; s.dispatchEvent(new Event('input', { bubbles: true })); document.querySelector('.ag').scrollIntoView(); })()");
            await p.WaitForText("On, but negative", 5);
        }),
        new("about-digits", "/digits", async p => { await p.Eval("(() => { const b = document.querySelector('.nl-about button'), r = b.getBoundingClientRect(); b.dispatchEvent(new MouseEvent('click', { bubbles: true, clientX: r.x + 20, clientY: r.y + 10 })); })()"); await p.WaitForText("What to expect", 5); }),
        new("about-gpt", "/gpt", async p => { await p.Eval("(() => { const b = document.querySelector('.nl-about button'), r = b.getBoundingClientRect(); b.dispatchEvent(new MouseEvent('click', { bubbles: true, clientX: r.x + 20, clientY: r.y + 10 })); })()"); await p.WaitForText("What to expect", 5); }),
        new("about-steps", "/steps", async p => { await p.Eval("(() => { const b = document.querySelector('.nl-about button'), r = b.getBoundingClientRect(); b.dispatchEvent(new MouseEvent('click', { bubbles: true, clientX: r.x + 20, clientY: r.y + 10 })); })()"); await p.WaitForText("What to expect", 5); }),
        new("use-it", "/", async p =>
        {
            await p.Select("Problem", "NoisyLine");
            for (var i = 2; i > 0; i--) { await p.Eval($"document.querySelector('[aria-label=\"Remove hidden layer {i}\"]').click()"); await Task.Delay(400); }
            await p.Click("▶ Run"); await p.WaitForText("Solved", 20); await Task.Delay(3000); await p.Click("⏸ Pause");
            await p.Click("Use it"); await p.Eval("document.querySelectorAll('.ui details')[1].open = true");
            await p.Wait("Math.abs(document.querySelector('.ui-answer').innerText.replace('y = ', '') - 0.45) < 0.03", 5, "about 0.45 for 0.5");
            await p.Draw(".ui fluent-button", [(20, 12)]); await p.WaitForText("Copied", 5); // copying needs a real click
        }, ".ui"),
        new("guide-gates", "/", async p => // the exercise in website/guide.html
        {
            const string Right = "document.querySelectorAll('.nl-stat b')[1].innerText";
            await p.Select("Problem", "GateAnd");
            await p.Eval("document.querySelector('[aria-label=\"Remove hidden layer 2\"]').click()"); await Task.Delay(400);
            await p.Eval("document.querySelector('[aria-label=\"Remove hidden layer 1\"]').click()"); await Task.Delay(400);
            await p.Select("Learning rate", "7"); await p.Select("Speed", "3"); await p.Click("▶ Run"); await p.WaitForText("Solved", 20);
            await p.Select("Problem", "GateXor"); await p.Eval("[...document.querySelectorAll('fluent-button')].find(b => b.textContent.trim() == '▶ Run')?.click()");
            await p.WaitForText("Stuck: no hidden layer", 20); await p.Wait($"{Right} != '100%'", 1, "XOR not to be solved by one neuron");
            await p.Click("+ Hidden layer"); await p.Eval("[...document.querySelectorAll('fluent-button')].find(b => b.textContent.trim() == '▶ Run')?.click()");
            await p.WaitForText("Solved", 30); await p.Click("⏸ Pause");
        }),
        new("back-forward", "/", async p =>
        {
            const string At = "[location.pathname, ...['Back', 'Forward'].map(n => document.querySelector(`fluent-button[aria-label=${n}]`).disabled ? '-' : n)].join(' ')";
            Task Expect(string where) => p.Wait($"{At} == '{where}'", 5, where);
            Task Press(string name) => p.Eval($"document.querySelector('fluent-button[aria-label={name}]').click()");
            Task Menu(string page) => p.Eval($"document.querySelector('.nl-nav a[href=\"{page}\"]').click()");
            await Expect("/ - -");
            await p.Select("Problem", "GateNor"); await p.Click("Epoch");
            await Menu("/concepts"); await Expect("/concepts Back -");
            await Menu("/concepts"); await Menu("/lessons"); await Expect("/lessons Back -");
            await Press("Back"); await Expect("/concepts Back Forward");
            await Press("Back"); await Expect("/ - Forward");
            await p.Wait("document.querySelector('select[aria-label=Problem]').value == 'GateNor' && document.querySelector('.nl-stat b').innerText == '1'", 5, "the same experiment, still at epoch 1");
            await Press("Forward"); await Expect("/concepts Back Forward");
            await p.Eval("history.back()"); await Expect("/ - Forward"); // the mouse's back button
            await Menu("/digits"); await Expect("/digits Back -"); // somewhere new: nothing is forward now
            await Press("Back"); await Expect("/ - Forward");
        }),
        new("settings", "/settings", _ => Task.CompletedTask)
    ];

    public static Process StartBrowser(int port)
    {
        var profile = Path.Combine(Path.GetTempPath(), "neuralnetworklab-preview", $"browser-{port}");
        return Process.Start(new ProcessStartInfo(Browser)
        {
            ArgumentList = { "--headless=new", $"--remote-debugging-port={port}", $"--user-data-dir={profile}", "--no-first-run", "--window-size=1500,950", "about:blank" }
        })!;
    }

    public static async Task<int> RunAsync(string address, int browserPort, string folder, ISet<string> options)
    {
        Directory.CreateDirectory(folder);
        var dark = options.Remove("dark");
        var site = options.Remove("site"); // sharper WebP pictures, for website/img/screens
        using var browser = StartBrowser(browserPort);
        var failures = 0;
        try
        {
            await using var cdp = await Cdp.ConnectAsync(browserPort, TimeSpan.FromSeconds(30));
            var page = new Page(cdp, address);
            await cdp.SendAsync("Emulation.setEmulatedMedia", new { features = new[] { new { name = "prefers-color-scheme", value = dark ? "dark" : "light" } } });
            if (site)
            {
                await cdp.SendAsync("Emulation.setDeviceMetricsOverride", new { width = 1440, height = 900, deviceScaleFactor = 2, mobile = false });
            }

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
                var ending = $"{(dark ? "-dark" : "")}.{(site ? "webp" : "png")}";
                await page.Save(Path.Combine(folder, shot.Name + ending));
                if (site && shot.Part is { } part)
                {
                    await page.Save(Path.Combine(folder, $"{shot.Name}-part{ending}"), part);
                }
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

        /// <summary>Picks from a list by what it says, where the order depends on what else is there.</summary>
        public async Task Choose(string label, string text)
        {
            await Eval($"(() => {{ const s = document.querySelector('select[aria-label={Js(label)}]'); s.value = [...s.options].find(o => o.text == {Js(text)}).value; s.dispatchEvent(new Event('change', {{ bubbles: true }})); }})()");
            await Task.Delay(300);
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

        public async Task Save(string file, string? part = null)
        {
            var options = new Dictionary<string, object> { ["format"] = Path.GetExtension(file)[1..] };
            if (file.EndsWith(".webp", StringComparison.Ordinal))
            {
                options["quality"] = 82;
            }

            if (part is not null)
            {
                var at = (await Eval($"(() => {{ const e = document.querySelector({Js(part)}), c = e.closest('.nl-card') ?? e; c.scrollIntoView({{ block: 'center' }}); const r = c.getBoundingClientRect(); return [r.x, r.y, r.width, r.height]; }})()"))!.Value;
                options["clip"] = new { x = at[0].GetDouble(), y = at[1].GetDouble(), width = at[2].GetDouble(), height = at[3].GetDouble(), scale = 1 };
            }

            var picture = await cdp.SendAsync("Page.captureScreenshot", options);
            await File.WriteAllBytesAsync(file, picture.GetProperty("data").GetBytesFromBase64());
        }
    }
}
