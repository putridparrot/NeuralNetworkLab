using System.Text.RegularExpressions;

namespace NeuralNetworkLab.Core.Tests;

public class DownloadLinkTests
{
    /// <summary>The website's download buttons name the version, so it has to change along with the app's.</summary>
    [Fact]
    public void TheWebsiteOffersThisVersionForEverySystem()
    {
        string Read(params string[] path) => File.ReadAllText(Path.Combine([TutorialTests.Root, .. path]));
        var version = Regex.Match(Read("src", "NeuralNetworkLab.Desktop", "NeuralNetworkLab.Desktop.csproj"), "<Version>(.+)</Version>").Groups[1].Value;
        var systems = Regex.Matches(Read(".github", "workflows", "release.yml"), @"system: ([\w-]+)").Select(m => m.Groups[1].Value).ToArray();
        Assert.Equal(4, systems.Length);

        var page = Read("website", "index.html");
        var expected = systems.Select(s => $"{AppIdentity.Source}/releases/download/v{version}/NeuralNetworkLab-{version}-{s}.{(s.StartsWith("linux") ? "tar.gz" : "zip")}");
        Assert.Equal(expected.Order(), Regex.Matches(page, "href=\"([^\"]+/releases/download/[^\"]+)\"").Select(m => m.Groups[1].Value).Order());
        Assert.Contains($"Version {version},", page);
    }
}
