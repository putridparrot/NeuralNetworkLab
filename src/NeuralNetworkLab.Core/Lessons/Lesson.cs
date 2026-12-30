using NeuralNetworkLab.Activations;
using NeuralNetworkLab.Datasets;
using NeuralNetworkLab.Initialisers;
using NeuralNetworkLab.Networks;
using NeuralNetworkLab.Optimisers;
using NeuralNetworkLab.Training;

namespace NeuralNetworkLab.Lessons;

/// <summary>One thing to do in a lesson.</summary>
/// <param name="Task">What to do.</param>
/// <param name="Finding">What it shows, revealed once it's done.</param>
/// <param name="Setup">The experiment to start from, or null to carry on with the one that's there.</param>
/// <param name="Done">Whether the current run shows it, or null for "press Next when you've seen it".</param>
public sealed record LessonStep(string Task, string Finding, ExperimentSpec? Setup = null, Func<TrainingSnapshot, ExperimentSpec, bool>? Done = null);

/// <param name="Page">Where it's done: "/" (the Lab), "/digits" or "/gpt".</param>
/// <param name="Concepts">Concepts to read alongside.</param>
public sealed record Lesson(string Id, string Title, string Question, string Page, IReadOnlyList<string> Concepts, IReadOnlyList<LessonStep> Steps);

public static class LessonLibrary
{
    private static readonly ExperimentSpec Base = new();

    private static LayerSpec[] Layers(ActivationKind activation, params int[] neurons) => neurons.Select(n => new LayerSpec(n, activation)).ToArray();

    private static readonly ExperimentSpec Deep = Base with
    {
        Problem = ProblemKind.Circles, HiddenLayers = Layers(ActivationKind.Sigmoid, 6, 6, 6, 6, 6), Optimiser = OptimiserKind.Sgd, LearningRate = 0.1f
    };

    private static readonly ExperimentSpec Overfit = Base with
    {
        Problem = ProblemKind.Moons, SampleCount = 60, Noise = 0.28f, TestShare = 0.5f, HiddenLayers = Layers(ActivationKind.Tanh, 16, 16), LearningRate = 0.02f
    };

    public static readonly IReadOnlyList<Lesson> All =
    [
        new("neuron", "A single neuron", "What can one neuron do?", "/", ["neuron", "weight", "bias"],
        [
            new("There is no hidden layer here: two inputs go straight to one output neuron. Press Run and wait for it to separate the two groups.",
                "One neuron draws one straight line. Blue on one side, orange on the other.",
                Base with { Problem = ProblemKind.Blobs, HiddenLayers = [], LearningRate = 0.05f }, (s, _) => s.Epoch > 5 && s.TrainAccuracy > 0.95),
            new("Click the output neuron in the diagram and drag its weights and bias.",
                "The weights turn the line; the bias slides it. Learning is just finding good values for these three numbers.")
        ]),
        new("xor", "Why hidden layers matter", "Why can't one neuron solve XOR?", "/", ["hidden-layer", "neurons"],
        [
            new("Blue points are in two opposite corners. Run it for at least 100 epochs with no hidden layer.",
                "It's stuck near 50%, no better than guessing. No single straight line separates opposite corners.",
                Base with { Problem = ProblemKind.Xor, HiddenLayers = [], LearningRate = 0.03f }, (s, e) => s.Epoch >= 100 && e.HiddenLayers.Count == 0),
            new("Now use this setup, with a hidden layer of 4 neurons, and run it until it's over 95% right.",
                "Each hidden neuron draws its own line, and the output combines them into corners. Look at the small pictures on the neurons.",
                Base with { Problem = ProblemKind.Xor, HiddenLayers = Layers(ActivationKind.Tanh, 4), LearningRate = 0.03f }, (s, e) => e.HiddenLayers.Count > 0 && s.TrainAccuracy >= 0.95),
            new("Remove neurons from the hidden layer, one at a time, running it after each. How few can still do it?",
                "Two can be enough in theory, but often get stuck. A few spare neurons make learning much more reliable.")
        ]),
        new("activation", "What activations are for", "What happens without a bend?", "/", ["activation"],
        [
            new("Two hidden layers of 6, but every activation is Linear. Run for 100 epochs.",
                "All those neurons, and still a straight edge. Linear layers stacked up are just one linear layer.",
                Base with { HiddenLayers = Layers(ActivationKind.Linear, 6, 6) }, (s, e) => s.Epoch >= 100 && e.HiddenLayers.All(l => l.Activation == ActivationKind.Linear)),
            new("Use this setup: the same network with ReLU. Run it until it's over 95% right.",
                "ReLU has one sharp bend, so the shape has straight sides and corners.",
                Base with { HiddenLayers = Layers(ActivationKind.ReLU, 6, 6) }, (s, e) => e.HiddenLayers.Any(l => l.Activation == ActivationKind.ReLU) && s.TrainAccuracy >= 0.95),
            new("Now Tanh. Compare the shape's edge.",
                "Tanh is smooth, so the edge is a curve. Neither is right or wrong: it's a question of what suits the problem.",
                Base with { HiddenLayers = Layers(ActivationKind.Tanh, 6, 6) }, (s, e) => e.HiddenLayers.Any(l => l.Activation == ActivationKind.Tanh) && s.TrainAccuracy >= 0.95)
        ]),
        new("learning-rate", "Choosing a learning rate", "How big should each step be?", "/", ["learning-rate", "gradient", "loss"],
        [
            new("The learning rate is tiny: 0.0005. Run for 50 epochs, then press Keep run so you can compare.",
                "The loss creeps down. It would get there, but you'd be waiting.",
                Base with { Optimiser = OptimiserKind.Sgd, LearningRate = 0.0005f }, (s, e) => s.Epoch >= 50 && e.LearningRate < 0.001f),
            new("Now 0.3. Run for 50 epochs or more and keep this one too.",
                "Much faster. The chart shows both runs, so you can see the difference.",
                Base with { Optimiser = OptimiserKind.Sgd, LearningRate = 0.3f }, (s, e) => s.Epoch >= 50 && e.LearningRate is > 0.05f and < 1),
            new("Now 30, which is far too big. Run it.",
                "Each step jumps right over the answer. The loss leaps about and usually ends up worse than where it started.",
                Base with { Optimiser = OptimiserKind.Sgd, LearningRate = 30 }, (s, e) => s.Epoch >= 10 && e.LearningRate >= 10)
        ]),
        new("shape", "Wide or deep?", "Is it better to add neurons or layers?", "/", ["neurons", "hidden-layer"],
        [
            new("Spirals are hard. Try one hidden layer of 4 and run for 300 epochs.",
                "Not enough: 4 neurons can't bend the shape around often enough.",
                Base with { Problem = ProblemKind.Spirals, Noise = 0.01f, SampleCount = 300, HiddenLayers = Layers(ActivationKind.Tanh, 4), LearningRate = 0.02f }, (s, e) => s.Epoch >= 300 && e.HiddenLayers.Count == 1),
            new("Now one layer of 16. Run for 300 epochs and press Keep run.",
                "Better. More neurons mean more pieces to build the shape from.",
                Base with { Problem = ProblemKind.Spirals, Noise = 0.01f, SampleCount = 300, HiddenLayers = Layers(ActivationKind.Tanh, 16), LearningRate = 0.02f }, (s, e) => s.Epoch >= 300 && e.HiddenLayers is [{ Neurons: >= 10 }]),
            new("Now three layers of 8, and compare the curves and the number of parameters.",
                "Depth lets later layers reuse what earlier ones found, so a deeper network can often do more for its size.",
                Base with { Problem = ProblemKind.Spirals, Noise = 0.01f, SampleCount = 300, HiddenLayers = Layers(ActivationKind.Tanh, 8, 8, 8), LearningRate = 0.02f }, (s, e) => s.Epoch >= 100 && e.HiddenLayers.Count >= 3)
        ]),
        new("initialisation", "Where weights start", "Why not start at zero?", "/", ["initialisation", "seed"],
        [
            new("Every weight starts at exactly 0. Run for 50 epochs.",
                "Nothing happens. Every neuron is identical and every gradient through them is zero.",
                Base with { Initialiser = InitialiserKind.Zeros }, (s, e) => s.Epoch >= 50 && e.Initialiser == InitialiserKind.Zeros),
            new("Now with Xavier. Run it until it's over 95% right.",
                "Random starts make each neuron different, so each finds its own job.",
                Base with { Initialiser = InitialiserKind.Xavier }, (s, e) => e.Initialiser != InitialiserKind.Zeros && s.TrainAccuracy >= 0.95),
            new("Change the seed a few times and run each one.",
                "Different starts take different routes, but a big enough network usually gets there.")
        ]),
        new("overfitting", "Memorising or learning?", "Can a network do too well?", "/", ["overfitting", "test-set", "regularisation", "dropout"],
        [
            new("Few, noisy points and a big network. Run for 400 epochs and watch both lines on the chart. Then press Keep run.",
                "The training loss keeps falling while the test loss climbs. The shape wraps around single points: it's learning the noise.",
                Overfit, (s, e) => s.Epoch >= 400 && e.L2 == 0),
            new("The same again with L2 at 0.01. Run for 400 epochs.",
                "Weights are kept small, so the boundary stays smooth and the test loss stays lower.",
                Overfit with { L2 = 0.01f }, (s, e) => s.Epoch >= 400 && e.L2 > 0),
            new("L2 back to 0, but 600 points instead of 60. Run for 100 epochs.",
                "With enough examples there's nothing to gain from memorising. More data is the best cure.",
                Overfit with { SampleCount = 600 }, (s, e) => s.Epoch >= 100 && e.SampleCount >= 500)
        ]),
        new("optimisers", "Optimisers compared", "Is there a better way downhill?", "/", ["optimiser", "batch-size"],
        [
            new("Plain SGD at 0.03. Run for 100 epochs and press Keep run.",
                "Steady but slow. Every weight gets the same size of step.",
                Base with { Optimiser = OptimiserKind.Sgd, LearningRate = 0.03f }, (s, e) => s.Epoch >= 100 && e.Optimiser == OptimiserKind.Sgd),
            new("Momentum, at the same learning rate. Run for 100 epochs and keep it.",
                "It builds up speed, reaching the same loss in far fewer epochs.",
                Base with { Optimiser = OptimiserKind.Momentum, LearningRate = 0.03f }, (s, e) => s.Epoch >= 100 && e.Optimiser == OptimiserKind.Momentum),
            new("Adam, at the same learning rate. Run for 100 epochs.",
                "Adam sets a step size for each weight, so it copes with most problems without much tuning.",
                Base with { Optimiser = OptimiserKind.Adam, LearningRate = 0.03f }, (s, e) => s.Epoch >= 100 && e.Optimiser == OptimiserKind.Adam)
        ]),
        new("vanishing", "Vanishing gradients", "Why were deep networks once so hard?", "/", ["vanishing-gradients", "backpropagation"],
        [
            new("Five hidden layers of Sigmoid neurons. Run for 100 epochs, and look at the gradient sizes under the diagram.",
                "The first layers' gradients are tiny next to the last layer's. They get almost no signal, so the network goes nowhere.",
                Deep, (s, e) => s.Epoch >= 100 && e.HiddenLayers.Count >= 3 && e.HiddenLayers.All(l => l.Activation == ActivationKind.Sigmoid)),
            new("The same network with ReLU and He starting weights. Run it until it's over 95% right.",
                "ReLU's slope is 1 when it's on, so blame gets back to the first layer undiminished.",
                Deep with { HiddenLayers = Layers(ActivationKind.ReLU, 6, 6, 6, 6, 6), Initialiser = InitialiserKind.He }, (s, e) => e.HiddenLayers.Any(l => l.Activation == ActivationKind.ReLU) && s.TrainAccuracy >= 0.95)
        ]),
        new("features", "Better inputs", "Can the right input do a layer's job?", "/", ["inputs"],
        [
            new("A circle, no hidden layer, but the inputs are x₁² and x₂² instead of x₁ and x₂. Run it until it's over 95% right.",
                "Solved with one neuron. Squaring turned \"inside the circle\" into a straight line. Hidden layers find transformations like this by themselves.",
                Base with { Features = [InputFeature.X1Squared, InputFeature.X2Squared], HiddenLayers = [], LearningRate = 0.1f }, (s, e) => e.HiddenLayers.Count == 0 && s.TrainAccuracy >= 0.95),
            new("Now choose the XOR quadrants problem and find the one input that solves it with no hidden layer.",
                "x₁x₂ is positive in two opposite corners and negative in the others: exactly the pattern.",
                null, (s, e) => e is { Problem: ProblemKind.Xor, HiddenLayers.Count: 0 } && s.TrainAccuracy >= 0.95)
        ]),
        new("filters", "Seeing shapes", "Why do networks for pictures use filters?", "/digits", ["filters", "pooling", "test-set"],
        [
            new("Set Filters to Off and press Run. Pause after about 20 epochs. Note how many test digits it gets right, then how many when they're moved one pixel sideways.",
                "About 95% right, but only about half once they've moved. It has a separate weight for every pixel, so a stroke one pixel along is something new to it."),
            new("Set Filters to 16 and run it for about 20 epochs again.",
                "About 97% right, and about two thirds when moved. That's better but not cured: the filters find a stroke anywhere, but the layers after them still care where it was."),
            new("Draw a digit, and look at what each filter found in it.",
                "Some filters light up along upright strokes, others along level or sloping ones, or at edges. Nobody told them to look for those. Some are harder to put into words."),
            new("One run can be lucky. Go to the Sweep page, start from Digits, choose Filters as the setting to try and press Run.",
                "Each number of filters is tried from several seeds. More filters score better, but take longer to train. Look at how much the dots for Off and 4 overlap: with one run of each, you could have been misled.")
        ]),
        new("next-character", "Predicting the next character", "How does ChatGPT write?", "/gpt", ["token", "attention", "temperature", "chatgpt"],
        [
            new("Choose the Small talk text and press Run. Read what it writes as the loss falls.",
                "First noise, then letters in the right proportions, then words, then whole lines. Nobody told it what a word is."),
            new("After about 1,500 steps, say hello to it in the chat box.",
                "It isn't answering you: it's continuing the text after \"Bot:\" with the characters it finds most likely."),
            new("Look at the attention picture and move between the heads.",
                "Bright squares are what each character looked back at. Different heads look for different things."),
            new("Turn the temperature to 0, then to 2, asking the same thing each time.",
                "At 0 it always gives the same answer. At 2 unlikely characters get chosen and it falls apart.")
        ])
    ];

    public static Lesson? Find(string? id) => All.FirstOrDefault(l => l.Id == id);
}
