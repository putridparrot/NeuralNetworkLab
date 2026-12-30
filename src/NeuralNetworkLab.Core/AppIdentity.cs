namespace NeuralNetworkLab;

public static class AppIdentity
{
    public const string DisplayName = "Neural Network Lab";
    public const string Website = "https://putridparrot.github.io/NeuralNetworkLab/";
    public const string Source = "https://github.com/putridparrot/NeuralNetworkLab";

    /// <summary>Settings, the window's position and saved experiments: ~/.neuralnetworklab.</summary>
    public static readonly string DataFolder = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), ".neuralnetworklab");

    public static string DataFile(string name) => Path.Combine(DataFolder, name);
}
