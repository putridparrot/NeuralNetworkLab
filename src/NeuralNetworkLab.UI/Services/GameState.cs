using NeuralNetworkLab.Games;

namespace NeuralNetworkLab.Services;

/// <summary>What the Learn to play page is working on.</summary>
public sealed class GameState : IDisposable
{
    public GameState() => Session = Create();

    public GameSpec Spec { get; private set; } = new();
    public GameTrainingSession Session { get; private set; }
    public bool IsRunning => Session.IsRunning;

    /// <summary>Games a second, or 0 for as fast as it goes.</summary>
    public double Speed { get; private set; } = 30;

    public void Change(GameSpec spec)
    {
        var restart = spec.Neurons != Spec.Neurons || spec.Seed != Spec.Seed;
        Spec = spec;
        if (restart)
        {
            Reset();
        }
        else
        {
            Session.Update(spec);
        }
    }

    public void SetSpeed(double speed) => Session.UnitsPerSecond = Speed = speed;

    public void Reset()
    {
        Session.Dispose();
        Session = Create();
    }

    public void Dispose() => Session.Dispose();

    private GameTrainingSession Create() => new(Spec) { UnitsPerSecond = Speed };
}
