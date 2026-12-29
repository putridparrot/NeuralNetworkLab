namespace NeuralNetworkLab.Services;

/// <summary>Whether the app is dark right now ("System" resolved), for the pictures drawn in C#.</summary>
public sealed class ThemeState
{
    public bool IsDark { get; private set; }

    public event Action? Changed;

    public void Set(bool isDark)
    {
        if (isDark != IsDark)
        {
            IsDark = isDark;
            Changed?.Invoke();
        }
    }
}
