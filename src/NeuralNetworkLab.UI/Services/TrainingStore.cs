using System.Text.Json;
using System.Text.Json.Serialization;

namespace NeuralNetworkLab.Services;

/// <summary>Files of what networks have learnt, one for each page that keeps it.</summary>
/// <param name="folder">Where they go, or null not to keep any.</param>
public sealed class TrainingStore(string? folder = null)
{
    private static readonly JsonSerializerOptions Json = new() { Converters = { new JsonStringEnumConverter() } };

    public string? Folder { get; } = folder;

    /// <summary>What went wrong the last time something was saved, if anything did.</summary>
    public string? Error { get; private set; }

    /// <summary>What was saved, or null if there's nothing that can be read.</summary>
    public T? Open<T>(string name) where T : class
    {
        try
        {
            return Folder is not null && File.Exists(FileFor(name)) ? JsonSerializer.Deserialize<T>(File.ReadAllText(FileFor(name)), Json) : null;
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException or JsonException or NotSupportedException or ArgumentException)
        {
            return null; // it can be learnt again
        }
    }

    /// <summary>Saves it in place of what was there. False if it couldn't.</summary>
    public bool Save<T>(string name, T saved)
    {
        if (Folder is null)
        {
            return false;
        }

        try
        {
            Directory.CreateDirectory(Folder);
            var file = FileFor(name);
            File.WriteAllText(file + ".new", JsonSerializer.Serialize(saved, Json));
            File.Move(file + ".new", file, overwrite: true); // so there's always a whole one, whatever happens half way
            Error = null;
            return true;
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            Error = $"What's been learnt couldn't be saved: {e.Message}";
            return false;
        }
    }

    public void Delete(string name)
    {
        try
        {
            if (Folder is not null && File.Exists(FileFor(name)))
            {
                File.Delete(FileFor(name));
            }
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            Error = $"What was learnt before couldn't be removed: {e.Message}";
        }
    }

    private string FileFor(string name) => Path.Combine(Folder!, $"{name}.json");
}
