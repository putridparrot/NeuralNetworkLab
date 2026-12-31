using NeuralNetworkLab.Activations;
using NeuralNetworkLab.Datasets;
using NeuralNetworkLab.Initialisers;
using NeuralNetworkLab.Losses;
using NeuralNetworkLab.Networks;
using NeuralNetworkLab.Optimisers;
using NeuralNetworkLab.Training;

namespace NeuralNetworkLab.Games;

/// <param name="Exploration">The share of moves made at random while learning, to find out what they lead to.</param>
/// <param name="Future">How much a reward one move later is worth now. At 0 only the very next move counts.</param>
public sealed record GameSpec(int Neurons = 24, float LearningRate = 0.003f, float Exploration = 0.2f, float Future = 0.9f, int Seed = 1);

/// <param name="Caught">The share of all possible games it would catch, with no moves made at random.</param>
/// <param name="History">That share as it learnt, with the number of games in place of epochs.</param>
public sealed record GameSnapshot(DenseNetwork Network, int Games, double Caught, IReadOnlyList<LossPoint> History, bool Diverged);

/// <summary>
/// Learns the game by playing it (Q-learning). There are no right answers to copy: the network guesses the reward each move will lead to
/// in the end, plays the move it thinks best, and corrects its guesses by what happens next.
/// </summary>
public sealed class GameTrainingSession : BackgroundTrainer
{
    private const int MaxMemories = 5000;
    private const int BatchSize = 32;
    private const int CopyEvery = 25; // games
    private const int ScoreEvery = 10;
    private const int MaxHistory = 500;

    private readonly record struct Memory(CatchState Before, CatchMove Move, CatchState After);

    private readonly DenseNetwork _network;
    private readonly Optimiser _optimiser = new Adam();
    private readonly Random _random;
    private readonly List<Memory> _memories = [];
    private readonly List<LossPoint> _history = [];
    private DenseNetwork _judge;
    private int _oldest;
    private int _games;
    private int _historyEvery = ScoreEvery;
    private double _caught;
    private bool _diverged;
    private volatile GameSpec _spec;
    private volatile GameSnapshot _current;

    public GameTrainingSession(GameSpec spec)
    {
        _spec = spec;
        _random = new Random(spec.Seed);
        _network = DenseNetwork.Create(CatchGame.InputNames.Count, [new LayerSpec(spec.Neurons, ActivationKind.ReLU), new LayerSpec(spec.Neurons, ActivationKind.ReLU)],
            CatchGame.MoveNames.Count, ActivationKind.Linear, InitialiserKind.He, spec.Seed);
        _judge = _network.Clone();
        Score();
        _current = Snapshot();
    }

    public GameSnapshot Current => _current;

    /// <summary>Applies settings that can change while it learns. Another number of neurons needs a new session.</summary>
    public void Update(GameSpec spec) => _spec = spec;

    /// <summary>One game, then stop.</summary>
    public void StepGame()
    {
        Pause();
        WithState(() => Advance());
    }

    /// <summary>The move it thinks best. The rewards it expects are left in the network's outputs.</summary>
    public static CatchMove Best(DenseNetwork network, CatchState state) => (CatchMove)Dataset.Largest(network.Forward(CatchGame.Inputs(state)));

    protected override bool Advance()
    {
        if (_diverged)
        {
            return false;
        }

        var spec = _spec;
        var state = CatchGame.Starts[_random.Next(CatchGame.Starts.Count)];
        while (!CatchGame.IsOver(state))
        {
            var move = _random.NextSingle() < spec.Exploration ? (CatchMove)_random.Next(3) : Best(_network, state);
            var next = CatchGame.Next(state, move);
            Remember(new Memory(state, move, next));
            Learn(spec);
            state = next;
        }

        _games++;
        if (_games % CopyEvery == 0)
        {
            _judge = _network.Clone();
        }

        if (_games % ScoreEvery == 0)
        {
            Score();
        }

        return !_diverged;
    }

    /// <summary>
    /// Learns from a few moves picked from its memory, so that it isn't only ever learning from the game it's in. For the move
    /// that was made, the right answer is the reward it got, plus what it now expects from the best move after that. The other
    /// moves weren't tried, so their answers are left as they were.
    /// </summary>
    private void Learn(GameSpec spec)
    {
        _network.ClearGradients();
        for (var i = 0; i < BatchSize; i++)
        {
            var (before, move, after) = _memories[_random.Next(_memories.Count)];
            var worth = CatchGame.Reward(after);
            if (!CatchGame.IsOver(after) && spec.Future > 0)
            {
                // judged by a copy that changes less often: chasing its own latest guesses can run away with it
                worth += spec.Future * _judge.Forward(CatchGame.Inputs(after)).Max();
            }

            float[] target = [.. _network.Forward(CatchGame.Inputs(before))];
            target[(int)move] = worth;
            _network.Backward(target, LossKind.MeanSquaredError);
        }

        foreach (var parameter in _network.Parameters)
        {
            for (var i = 0; i < parameter.Count; i++)
            {
                parameter.Gradients[i] /= BatchSize;
            }
        }

        _optimiser.Update(_network.Parameters, spec.LearningRate);
    }

    private void Remember(Memory memory)
    {
        if (_memories.Count < MaxMemories)
        {
            _memories.Add(memory);
            return;
        }

        _memories[_oldest] = memory;
        _oldest = (_oldest + 1) % MaxMemories;
    }

    /// <summary>Plays every possible game, without learning from them.</summary>
    private void Score()
    {
        _caught = CatchGame.Starts.Count(start =>
        {
            var state = start;
            while (!CatchGame.IsOver(state))
            {
                state = CatchGame.Next(state, Best(_network, state));
            }

            return CatchGame.IsCaught(state);
        }) / (double)CatchGame.Starts.Count;
        _diverged = _network.Parameters.Any(p => p.Values.Any(v => !float.IsFinite(v)));
        if (_games % _historyEvery != 0)
        {
            return;
        }

        _history.Add(new LossPoint(_games, _caught, null));
        if (_history.Count > MaxHistory)
        {
            _historyEvery *= 2;
            _history.RemoveAll(p => p.Epoch % _historyEvery != 0);
        }
    }

    protected override void Publish() => _current = Snapshot();

    private GameSnapshot Snapshot() => new(_network.Clone(), _games, _caught, _history.ToArray(), _diverged);
}
