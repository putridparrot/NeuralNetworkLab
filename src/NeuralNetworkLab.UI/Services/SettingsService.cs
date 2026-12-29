using System.Text.Json;
using System.Text.Json.Serialization;

namespace NeuralNetworkLab.Services;

public enum ThemeMode
{
    System,
    Light,
    Dark
}

public sealed record AppSettings
{
    public ThemeMode Theme { get; init; } = ThemeMode.System;
}

/// <summary>The app's settings, kept as a small JSON file.</summary>
public sealed class SettingsService
{
    private static readonly JsonSerializerOptions Json = new() { WriteIndented = true, Converters = { new JsonStringEnumConverter() } };
    private readonly string _file;

    public SettingsService(string file)
    {
        _file = file;
        try
        {
            Current = File.Exists(file) ? JsonSerializer.Deserialize<AppSettings>(File.ReadAllText(file), Json) ?? new AppSettings() : new AppSettings();
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException or JsonException)
        {
            Current = new AppSettings(); // unreadable: start from the defaults
        }
    }

    public AppSettings Current { get; private set; }

    public event Action? Changed;

    public void Update(AppSettings settings)
    {
        Current = settings;
        try
        {
            Directory.CreateDirectory(Path.GetDirectoryName(_file)!);
            File.WriteAllText(_file, JsonSerializer.Serialize(settings, Json));
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            // the setting still applies until the app closes
        }

        Changed?.Invoke();
    }
}
