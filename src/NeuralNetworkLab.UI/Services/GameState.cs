using NeuralNetworkLab.Games;
using NeuralNetworkLab.Training;

namespace NeuralNetworkLab.Services;

/// <summary>What the Learn to play page is working on.</summary>
public sealed class GameState : TrainedPage
{
    private sealed record Saved(GameSpec Spec, SavedRun Run);

    /// <param name="store">Where to keep what it learns.</param>
    public GameState(TrainingStore store) : base(store, "play")
    {
        var saved = Store.Open<Saved>(Name);
        Session = Carry(saved?.Spec is null ? null : saved.Run, run => new GameTrainingSession(saved!.Spec, run) { UnitsPerSecond = Speed }, Create);
        Spec = Opened is null ? Spec : saved!.Spec;
        IsKept();
    }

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

    public void Reset() => StartAgain(() =>
    {
        Session.Dispose();
        Session = Create();
    });

    protected override object? Progress => (Session.Current.Games, Spec);

    protected override bool Save() => Session.Save() is { } run && Store.Save(Name, new Saved(Spec, run));

    public override void Dispose() => Session.Dispose();

    private GameTrainingSession Create() => new(Spec) { UnitsPerSecond = Speed };
}
