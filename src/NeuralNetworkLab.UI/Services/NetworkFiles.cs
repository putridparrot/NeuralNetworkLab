namespace NeuralNetworkLab.Services;

/// <summary>Exported networks: files in ~/.neuralnetworklab/exports, to take somewhere else.</summary>
public sealed class NetworkFiles(string folder)
{
    /// <summary>Saves under a name, with a number added if there's one already. Gives back where it went, or what went wrong.</summary>
    public (string? Path, string? Error) Save(string name, string extension, string text)
    {
        try
        {
            Directory.CreateDirectory(folder);
            var path = Path.Combine(folder, name + extension);
            for (var i = 2; File.Exists(path); i++)
            {
                path = Path.Combine(folder, $"{name}-{i}{extension}");
            }

            File.WriteAllText(path, text);
            return (path, null);
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException or ArgumentException or NotSupportedException)
        {
            return (null, $"Couldn't save it: {e.Message}");
        }
    }
}
