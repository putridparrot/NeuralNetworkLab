using NeuralNetworkLab.Activations;
using NeuralNetworkLab.Datasets;
using NeuralNetworkLab.Initialisers;

namespace NeuralNetworkLab.Training;

public enum AdviceLevel
{
    Good,
    Info,
    Warning,
    Problem
}

/// <summary>Something worth knowing about a run, in plain words.</summary>
/// <param name="Concept">The concept that explains it further (see <see cref="Concepts.ConceptLibrary"/>).</param>
public sealed record Advice(AdviceLevel Level, string Title, string Text, string Concept);

/// <summary>Watches a run for the usual ways training goes wrong, and says what to try.</summary>
public static class TrainingAdvisor
{
    public static IReadOnlyList<Advice> Review(TrainingSnapshot now, ExperimentSpec spec)
    {
        var advice = new List<Advice>();
        if (now.Diverged)
        {
            advice.Add(new Advice(AdviceLevel.Problem, "Training blew up",
                $"The loss shot off towards infinity. Steps of {spec.LearningRate:0.####} overshoot, and each overshoot makes the next one bigger. Lower the learning rate and reset.", "learning-rate"));
            return advice;
        }

        var hidden = spec.HiddenLayers;
        var history = now.History;

        if (spec.Initialiser == InitialiserKind.Zeros && hidden.Count > 0)
        {
            advice.Add(new Advice(AdviceLevel.Warning, "Every neuron is a copy",
                "The weights all started at zero, so every neuron in a layer gets the same push and they never become different. Choose Xavier or He.", "initialisation"));
        }

        if (hidden.Count > 0 && hidden.All(l => l.Activation == ActivationKind.Linear))
        {
            advice.Add(new Advice(AdviceLevel.Warning, "The hidden layers add nothing",
                "With only Linear activations, any number of layers works out the same as one. Give a layer a curved or bent activation.", "activation"));
        }

        // layers bigger than a neuron or two losing over half to "always zero"
        for (var l = 0; l < hidden.Count; l++)
        {
            var dead = now.Layers[l].DeadNeurons;
            if (dead > 0 && dead * 2 >= hidden[l].Neurons)
            {
                advice.Add(new Advice(AdviceLevel.Warning, $"Dead neurons in hidden layer {l + 1}",
                    $"{dead} of {hidden[l].Neurons} ReLU neurons output 0 for every example, so their gradient is 0 and they can't recover. Try Leaky ReLU, a lower learning rate or another seed.", "dead-relu"));
            }
        }

        if (hidden.Count >= 3 && now.Epoch > 0 && spec.Initialiser != InitialiserKind.Zeros && now.Layers[^1].GradientSize > 1e-5
            && now.Layers[0].GradientSize < 0.02 * now.Layers[^1].GradientSize)
        {
            advice.Add(new Advice(AdviceLevel.Warning, "Vanishing gradients",
                $"The first layer's gradients are {now.Layers[^1].GradientSize / Math.Max(now.Layers[0].GradientSize, 1e-12):0} times smaller than the last layer's, so it hardly learns. Try ReLU or Tanh, better starting weights{(spec.CanSkip && !spec.Skips ? ", skip connections" : "")} or fewer layers.", "vanishing-gradients"));
        }

        if (history.Count >= 30 && now.TestLoss is { } test)
        {
            var best = history.Min(p => p.Test ?? double.MaxValue);
            if (test > 1.25 * best && test > 1.5 * now.TrainLoss && test - best > 0.01)
            {
                advice.Add(new Advice(AdviceLevel.Warning, "Overfitting",
                    $"The test loss was {best:0.###} and is now {test:0.###}, while the training loss kept falling. The network is memorising its examples. Try more examples, fewer neurons, L2 or dropout.", "overfitting"));
            }
        }

        if (history.Count >= 20)
        {
            var recent = history.Skip(history.Count - 20).Select(p => p.Train).ToArray();
            var rises = Enumerable.Range(1, recent.Length - 1).Count(i => recent[i] > recent[i - 1] * 1.15);
            if (rises >= 6 && now.TrainLoss > 0.005)
            {
                advice.Add(new Advice(AdviceLevel.Warning, "The loss is jumping about",
                    "Steps are too big to settle. Try a lower learning rate or a bigger batch.", "learning-rate"));
            }
            else if (!Solved(now) && history.Count >= 60 && recent[0] - recent[^1] < 0.002 * recent[0])
            {
                advice.Add(Stuck(now, spec));
            }
        }

        if (Solved(now) && now.Epoch > 0)
        {
            advice.Add(new Advice(AdviceLevel.Good, "Solved",
                now.TestAccuracy is { } accuracy
                    ? $"{accuracy:P0} right on examples it never trained on. See how small a network can still do it."
                    : "It gets the examples right. See how small a network can still do it.", "loss"));
        }

        if (advice.Count == 0)
        {
            advice.Add(now.Steps == 0
                ? new Advice(AdviceLevel.Info, "Ready", "The weights are random, so the answers are too. Press Run to start training.", "training")
                : new Advice(AdviceLevel.Info, "Learning", "The loss is moving. Try changing the learning rate while it runs.", "loss"));
        }

        return advice;
    }

    public static bool Solved(TrainingSnapshot now) =>
        (now.TestAccuracy ?? now.TrainAccuracy) is { } accuracy ? accuracy >= 0.97 && now.TrainAccuracy >= 0.97 : (now.TestLoss ?? now.TrainLoss) < 0.005;

    private static Advice Stuck(TrainingSnapshot now, ExperimentSpec spec)
    {
        // whether it has been given what a straight line needs
        var straight = Problem.IsStraight(spec.Problem) && spec.Features.Contains(InputFeature.X1)
            && (spec.Group == ProblemGroup.Curve || spec.Problem == ProblemKind.GateNot || spec.Features.Contains(InputFeature.X2));

        // even the true curve would be out by the noise. With few points the loss can be some way either side of that
        if (spec.Group == ProblemGroup.Curve && (straight || spec.HiddenLayers.Count > 0) && (now.TestLoss ?? now.TrainLoss) < 1.5 * spec.Noise * spec.Noise)
        {
            return new Advice(AdviceLevel.Good, "As good as it gets",
                "The loss has levelled off, and what's left is about the size of the noise. That's random, so no network could predict it.", "noise");
        }

        if (straight && spec.HiddenLayers.Count == 0)
        {
            return new Advice(AdviceLevel.Info, "Levelled off",
                "The loss has stopped falling. A straight line suits this problem, so a hidden layer is unlikely to help. " + (spec.Problem == ProblemKind.Blobs
                    ? "Where the groups overlap, no line can sort every point." : "Try a different learning rate."), "loss");
        }

        var noBend = spec.HiddenLayers.Count == 0 && spec.Group is not (ProblemGroup.Table or ProblemGroup.Csv or ProblemGroup.Forecast);
        return noBend
            ? new Advice(AdviceLevel.Info, "Stuck: no hidden layer",
                "Without a hidden layer the network can only draw a straight line through its inputs. Add a hidden layer, or an input that is already curved.", "hidden-layer")
            : new Advice(AdviceLevel.Info, "Levelled off",
                "The loss has stopped falling. Try a different learning rate, more neurons, another activation or a new seed.", "loss");
    }
}
