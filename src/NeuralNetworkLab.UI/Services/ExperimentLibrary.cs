using System.Text.Json;
using System.Text.Json.Nodes;
using System.Text.Json.Serialization;
using NeuralNetworkLab.Training;

namespace NeuralNetworkLab.Services;

/// <summary>Saved experiments: a JSON file each in ~/.neuralnetworklab/experiments, so they can be shared by copying.</summary>
public sealed class ExperimentLibrary(string folder)
{
    // next to the settings in the file, where versions that don't know about it take no notice
    private const string Trained = "Trained";
    private static readonly JsonSerializerOptions Json = new() { WriteIndented = true, Converters = { new JsonStringEnumConverter() } };

    public string Folder { get; } = folder;

    public IReadOnlyList<string> Names()
    {
        try
        {
            return Directory.Exists(Folder)
                ? Directory.GetFiles(Folder, "*.json").Select(f => Path.GetFileNameWithoutExtension(f)).Order(StringComparer.CurrentCultureIgnoreCase).ToArray()
                : [];
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            return [];
        }
    }

    /// <summary>Saves under a name, replacing one with the same name. Gives back what went wrong, or null.</summary>
    /// <param name="run">What it has learnt, or null if it hasn't.</param>
    public string? Save(string name, ExperimentSpec spec, SavedRun? run = null)
    {
        name = name.Trim();
        if (name.Length == 0 || name.IndexOfAny(Path.GetInvalidFileNameChars()) >= 0 || name.StartsWith('.') || name.IndexOfAny(['/', '\\', ':']) >= 0)
        {
            return "That name can't be used for a file. Try letters, numbers and spaces.";
        }

        try
        {
            Directory.CreateDirectory(Folder);
            var text = spec.ToJson();
            if (run is not null)
            {
                var file = JsonNode.Parse(text)!.AsObject();
                file[Trained] = JsonSerializer.SerializeToNode(run, Json);
                text = file.ToJsonString(Json);
            }

            File.WriteAllText(FileFor(name), text);
            return null;
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            return $"Couldn't save it: {e.Message}";
        }
    }

    public (ExperimentSpec? Spec, string? Error) Load(string name)
    {
        try
        {
            return (ExperimentSpec.FromJson(File.ReadAllText(FileFor(name))), null);
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException or JsonException)
        {
            return (null, $"Couldn't open {name}: {e.Message}");
        }
    }

    /// <summary>What a saved experiment had learnt, or null if there's nothing that can be read.</summary>
    public SavedRun? LoadTrained(string name)
    {
        try
        {
            return JsonNode.Parse(File.ReadAllText(FileFor(name)))?[Trained].Deserialize<SavedRun>(Json);
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException or JsonException or InvalidOperationException or NotSupportedException)
        {
            return null;
        }
    }

    private string FileFor(string name) => Path.Combine(Folder, $"{name}.json");
}
