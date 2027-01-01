using System.Net;
using System.Text;
using NeuralNetworkLab.Concepts;

namespace NeuralNetworkLab.Core.Tests;

/// <summary>
/// website/concepts.html has the app's own explanations. After changing one, run this test with the environment variable
/// UPDATE_WEBSITE set to 1, and it writes them to the page again.
/// </summary>
public class ConceptsPageTests
{
    private const string Start = "<!-- concepts: written by ConceptsPageTests -->\n";
    private const string End = "<!-- end of concepts -->\n";

    /// <summary>Where the website has more about a concept.</summary>
    private static readonly Dictionary<string, (string Address, string Text)> More = new()
    {
        ["neuron"] = ("tutorial.html#neuron", "Write one in C#"),
        ["hidden-layer"] = ("tutorial.html#hidden", "See why they're needed"),
        ["skip-connections"] = ("guide.html#skips", "Try them in the Lab"),
        ["gradient"] = ("tutorial.html#learning", "Watch it find a straight line"),
        ["backpropagation"] = ("tutorial.html#hidden", "Write it in C#"),
        ["activation"] = ("guide.html#activations", "Try a value on their graphs"),
        ["fine-tuning"] = ("guide.html#teach", "Teach it your handwriting"),
        ["filters"] = ("tutorial.html#filters", "Write them in C#"),
        ["pooling"] = ("guide.html#filters", "Try it on real handwriting"),
        ["recurrent"] = ("guide.html#memory", "Try it on a forecast"),
        ["autoencoder"] = ("guide.html#redraw", "Try it on real handwriting"),
        ["diffusion"] = ("guide.html#noise", "Watch it draw a digit"),
        ["reinforcement"] = ("guide.html#play", "Watch it learn a game"),
        ["hopfield"] = ("guide.html#remember", "Watch it repair a shape"),
        ["learning-rate"] = ("guide.html#sweep", "Find the best one with a sweep"),
        ["seed"] = ("guide.html#sweep", "Try many at once"),
        ["sweep"] = ("guide.html#sweep", "Run one in the app"),
        ["scaling"] = ("guide.html#csv", "Use your own data"),
        ["guessing"] = ("guide.html#csv", "Use your own data"),
        ["other-columns"] = ("guide.html#other-columns", "How to use them"),
        ["test-set"] = ("tutorial.html#network", "Hold some back in C#"),
        ["overfitting"] = ("guide.html#warnings", "How the app warns you"),
        ["adversarial"] = ("guide.html#fool", "Try it on a digit"),
        ["dead-relu"] = ("guide.html#warnings", "How the app warns you"),
        ["vanishing-gradients"] = ("history.html#layers", "How it was discovered"),
        ["embedding"] = ("guide.html#words", "Watch words find their places"),
        ["attention"] = ("history.html#attention", "Where it came from"),
        ["temperature"] = ("tutorial.html#language", "Try it in C#"),
        ["chatgpt"] = ("tutorial.html#language", "Write a tiny language model")
    };

    [Fact]
    public void ThePageSaysWhatTheAppSays()
    {
        var path = Path.Combine(TutorialTests.Root, "website", "concepts.html");
        var page = File.ReadAllText(path).ReplaceLineEndings("\n");
        var (start, end) = (page.IndexOf(Start, StringComparison.Ordinal) + Start.Length, page.IndexOf(End, StringComparison.Ordinal));
        var expected = Write();
        if (Environment.GetEnvironmentVariable("UPDATE_WEBSITE") == "1")
        {
            File.WriteAllText(path, page[..start] + expected + page[end..]);
            return;
        }

        Assert.True(page[start..end] == expected, "The app's concepts have changed. Run this test with UPDATE_WEBSITE=1 to update website/concepts.html.");
    }

    [Fact]
    public void LinksToConceptsGoSomewhere()
    {
        Assert.All(More.Keys, id => Assert.Contains(ConceptLibrary.All, c => c.Id == id));
        foreach (var file in Directory.GetFiles(Path.Combine(TutorialTests.Root, "website"), "*.html"))
        {
            foreach (var link in File.ReadAllText(file).Split("concepts.html#").Skip(1).Select(l => l[..l.IndexOf('"')]))
            {
                Assert.True(ConceptLibrary.All.Any(c => c.Id == link), $"{Path.GetFileName(file)} links to the concept {link}, which isn't there.");
            }
        }
    }

    private static string Write()
    {
        static string Html(string text) => WebUtility.HtmlEncode(text).Replace("&#39;", "'").Replace("&quot;", "\"");
        var html = new StringBuilder("<ul class=\"terms\">\n");
        foreach (var concept in ConceptLibrary.All.OrderBy(c => c.Title, StringComparer.OrdinalIgnoreCase))
        {
            html.Append($"    <li><a href=\"#{concept.Id}\">{Html(concept.Title)}</a></li>\n");
        }

        html.Append("</ul>\n");
        foreach (var section in ConceptLibrary.All.GroupBy(c => c.Section))
        {
            html.Append($"\n<section id=\"{Anchor(section.Key)}\">\n    <h2>{Html(section.Key)}</h2>\n");
            foreach (var concept in section)
            {
                html.Append($"    <article class=\"concept\" id=\"{concept.Id}\">\n        <h3>{Html(concept.Title)}</h3>\n        <p>{Html(concept.Summary)}</p>\n        <p class=\"soft\">{Html(concept.Detail)}</p>\n");
                if (concept.Formula is not null)
                {
                    html.Append($"        <p><code>{Html(concept.Formula)}</code></p>\n");
                }

                if (More.TryGetValue(concept.Id, out var more))
                {
                    html.Append($"        <p><a href=\"{more.Address}\">{Html(more.Text)}</a></p>\n");
                }

                html.Append("    </article>\n");
            }

            html.Append("</section>\n");
        }

        return html.ToString();
    }

    // not the same as any concept's own, such as "learning"
    private static string Anchor(string section) => "about-" + section.ToLowerInvariant().Replace(' ', '-');
}
