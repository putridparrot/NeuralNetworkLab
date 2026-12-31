using NeuralNetworkLab.Games;

namespace NeuralNetworkLab.Core.Tests;

public class GameTests
{
    [Fact]
    public void TheBallFallsAndBounces()
    {
        var state = new CatchState(CatchGame.Width - 2, 0, 1, 5);
        state = CatchGame.Next(state, CatchMove.Left);
        Assert.Equal(new CatchState(CatchGame.Width - 1, 1, 1, 4), state);
        Assert.Equal(new CatchState(CatchGame.Width - 2, 2, -1, 5), CatchGame.Next(state, CatchMove.Right));
        Assert.Equal(1, CatchGame.Next(new CatchState(3, 0, 0, 1), CatchMove.Left).Bat); // the wall stops the bat
    }

    [Fact]
    public void EveryGameCanBeWon()
    {
        static bool CanCatch(CatchState s, Dictionary<CatchState, bool> known) => CatchGame.IsOver(s) ? CatchGame.IsCaught(s)
            : known.TryGetValue(s, out var can) ? can : known[s] = Enum.GetValues<CatchMove>().Any(m => CanCatch(CatchGame.Next(s, m), known));
        var known = new Dictionary<CatchState, bool>();
        Assert.All(CatchGame.Starts, s => Assert.True(CanCatch(s, known)));
        Assert.Equal(0.28, CatchGame.ByChance, 0.005); // what the page and guide say
    }

    /// <summary>What the page, the lesson and the guide say, for a few seeds.</summary>
    [Fact]
    public void ItLearnsToPlayFromRewardsAlone()
    {
        static double[] Play(GameSpec spec) => Enumerable.Range(1, 3).AsParallel().Select(seed =>
        {
            using var session = new GameTrainingSession(spec with { Seed = seed });
            while (session.Current.Games < 1000)
            {
                session.StepGame();
            }

            return session.Current.Caught;
        }).ToArray();

        Assert.All(Play(new GameSpec()), c => Assert.True(c > 0.93, $"{c:P0}"));
        Assert.All(Play(new GameSpec(Exploration: 1)), c => Assert.True(c > 0.9, $"all random: {c:P0}"));
        Assert.All(Play(new GameSpec(Future: 0)), c => Assert.True(c < 0.75, $"no future: {c:P0}"));
    }

    [Fact]
    public void ItStopsWhenItBlowsUp()
    {
        using var session = new GameTrainingSession(new GameSpec(LearningRate: 1e30f));
        for (var i = 0; i < 30; i++)
        {
            session.StepGame();
        }

        Assert.True(session.Current.Diverged);
        Assert.True(session.Current.Games < 30);
    }
}
