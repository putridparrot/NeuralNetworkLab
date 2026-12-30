using System.Globalization;
using System.Net;
using System.Text.RegularExpressions;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;

namespace NeuralNetworkLab.Core.Tests;

/// <summary>The programs in website/tutorial.html are the ones in website/samples, and print what the page says.</summary>
public class TutorialTests
{
    // what dotnet run adds to a single file
    private const string Usings = "global using System; global using System.Collections.Generic; global using System.IO; global using System.Linq; global using System.Threading; global using System.Threading.Tasks;";
    private const string Classes = "\n// Layers of neurons";

    internal static readonly string Root = FindRoot();
    private static readonly string Page = Read("website", "tutorial.html");

    private static string FindRoot()
    {
        var folder = new DirectoryInfo(AppContext.BaseDirectory);
        while (!File.Exists(Path.Combine(folder.FullName, "NeuralNetworkLab.slnx")))
        {
            folder = folder.Parent ?? throw new InvalidOperationException("The tests aren't inside the repository.");
        }

        return folder.FullName;
    }

    private static string Read(params string[] path) => File.ReadAllText(Path.Combine([Root, .. path])).ReplaceLineEndings("\n");

    private static string[] Blocks(string kind, string sample) => Regex.Matches(Page, $"<code data-{kind}=\"{sample}\">(.*?)</code>", RegexOptions.Singleline)
        .Select(m => WebUtility.HtmlDecode(Regex.Replace(m.Groups[1].Value, "<[^>]+>", ""))).ToArray();

    [Fact]
    public void EverySampleIsOnThePageAsItIs()
    {
        var samples = Directory.GetFiles(Path.Combine(Root, "website", "samples"), "*.cs").Select(f => Path.GetFileNameWithoutExtension(f)).ToArray();
        Assert.Equal(8, samples.Length);
        foreach (var sample in samples)
        {
            var code = Read("website", "samples", sample + ".cs");
            Assert.Contains($"href=\"samples/{sample}.cs\"", Page);
            // the last three say their classes are the same as the network one's, rather than showing them again
            var shown = string.Join("\n\n", Blocks("sample", sample)) + (sample is "digits" or "filters" or "language" ? "\n" + Read("website", "samples", "network.cs")[Read("website", "samples", "network.cs").IndexOf(Classes, StringComparison.Ordinal)..] : "");
            Assert.Equal(code.TrimEnd(), shown.TrimEnd());
        }
    }

    [Fact]
    public void EverySamplePrintsWhatThePageSays()
    {
        foreach (var sample in new[] { "neuron", "learn", "gates", "xor", "network", "digits", "filters", "language" })
        {
            Assert.Equal(Assert.Single(Blocks("output", sample)), Run(sample, Path.Combine(Root, "src", "NeuralNetworkLab.Core", "Datasets", "Digits")));
        }
    }

    private static string Run(string sample, string argument)
    {
        var references = ((string)AppContext.GetData("TRUSTED_PLATFORM_ASSEMBLIES")!).Split(Path.PathSeparator).Select(p => MetadataReference.CreateFromFile(p));
        var compilation = CSharpCompilation.Create(sample, [CSharpSyntaxTree.ParseText(Usings), CSharpSyntaxTree.ParseText(Read("website", "samples", sample + ".cs"))],
            references, new CSharpCompilationOptions(OutputKind.ConsoleApplication, optimizationLevel: OptimizationLevel.Release, nullableContextOptions: NullableContextOptions.Enable));
        using var assembly = new MemoryStream();
        var built = compilation.Emit(assembly);
        Assert.Empty(built.Diagnostics.Where(d => d.Severity >= DiagnosticSeverity.Warning));

        var (output, culture) = (Console.Out, CultureInfo.CurrentCulture);
        using var text = new StringWriter();
        try
        {
            Console.SetOut(text);
            CultureInfo.CurrentCulture = CultureInfo.GetCultureInfo("en-GB");
            var main = System.Reflection.Assembly.Load(assembly.ToArray()).EntryPoint!;
            main.Invoke(null, [new[] { argument }]);
        }
        finally
        {
            Console.SetOut(output);
            CultureInfo.CurrentCulture = culture;
        }

        return text.ToString().ReplaceLineEndings("\n").TrimEnd();
    }
}
