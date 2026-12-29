using System.Text.Json;
using NeuralNetworkLab.Training;

namespace NeuralNetworkLab.Services;

/// <summary>Saved experiments: a JSON file each in ~/.neuralnetworklab/experiments, so they can be shared by copying.</summary>
public sealed class ExperimentLibrary(string folder)
{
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
    public string? Save(string name, ExperimentSpec spec)
    {
        name = name.Trim();
        if (name.Length == 0 || name.IndexOfAny(Path.GetInvalidFileNameChars()) >= 0 || name.StartsWith('.') || name.IndexOfAny(['/', '\\', ':']) >= 0)
        {
            return "That name can't be used for a file. Try letters, numbers and spaces.";
        }

        try
        {
            Directory.CreateDirectory(Folder);
            File.WriteAllText(FileFor(name), spec.ToJson());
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

    private string FileFor(string name) => Path.Combine(Folder, $"{name}.json");
}
