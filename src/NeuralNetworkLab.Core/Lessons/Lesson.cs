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

/// <param name="Idea">What it's about, for someone who has never met it: in plain words, with the new ones explained.</param>
/// <param name="Page">Where it's done: "/" (the Lab), "/steps", "/digits", "/digits/fool", "/digits/map", "/digits/noise", "/play", "/remember", "/words" or "/gpt".</param>
/// <param name="Concepts">Concepts to read alongside.</param>
public sealed record Lesson(string Id, string Title, string Question, string Idea, string Page, IReadOnlyList<string> Concepts, IReadOnlyList<LessonStep> Steps);

public static class LessonLibrary
{
    private static readonly ExperimentSpec Base = new();

    private static LayerSpec[] Layers(ActivationKind activation, params int[] neurons) => neurons.Select(n => new LayerSpec(n, activation)).ToArray();

    private static readonly ExperimentSpec Deep = Base with
    {
        Problem = ProblemKind.Circles, HiddenLayers = Layers(ActivationKind.Sigmoid, 6, 6, 6, 6, 6), Optimiser = OptimiserKind.Sgd, LearningRate = 0.1f
    };

    private static readonly ExperimentSpec Shallow = Base with
    {
        Problem = ProblemKind.Xor, HiddenLayers = Layers(ActivationKind.Sigmoid, 6, 6), LearningRate = 0.02f
    };

    private static readonly ExperimentSpec Overfit = Base with
    {
        Problem = ProblemKind.Moons, SampleCount = 60, Noise = 0.28f, TestShare = 0.5f, HiddenLayers = Layers(ActivationKind.Tanh, 16, 16), LearningRate = 0.02f
    };

    private static readonly ExperimentSpec Forecast = Base.WithProblem(ProblemKind.Forecast);

    public static readonly IReadOnlyList<Lesson> All =
    [
        new("picture", "Reading the picture", "Where do the colours come from?",
            "A neural network turns numbers into other numbers. Here two go in, a place on a square, and one comes out: how likely a point there is to be blue. Training shows it points whose colour is known and adjusts the network until its answers match. After that you can ask it about any place at all.",
            "/", ["picture", "inputs", "outputs"],
        [
            new("Look at the picture on the right. The dots are the data: each has a place, x₁ across and x₂ up, and a colour, which is the right answer. Press Run and watch what changes.",
                "The dots stayed put, because they're the examples it learns from. The background changed: that's what the network says, and it now agrees with nearly all the dots.",
                Base with { Problem = ProblemKind.Circles }, (s, _) => s.Epoch > 5 && s.TrainAccuracy > 0.95),
            new("Press Pause, then Use it. Type a place of your own for x₁ and x₂, then find that place in the picture.",
                "You get one number back: how likely it is that a point there is blue. In training, blue dots had the answer 1 and orange dots 0. So near 100% means blue, near 0% means orange, and there's no need for a second output. The background has the same colour at that place."),
            new("Set x₂ to 0, then try -0.8, -0.5, 0, 0.5 and 0.8 for x₁. That walks straight across the middle of the picture.",
                "The answer goes from orange to blue and back to orange. Only the place changed; the weights stayed the same. The app does this for 3,600 places in a grid and colours each by its answer, and that's the whole background. It's grey where the answer is near 50%, which is the border. Asking teaches the network nothing: it only learns from the dots."),
            new("Look at the small pictures on the neurons in the diagram.",
                "They're made in the same way, but each shows one neuron's own output: blue where it's high and orange where it's low. The first ones are simple, split by a straight edge. Each layer combines the one before, and the last neuron's picture is the big one.")
        ]),
        new("neuron", "A single neuron", "What can one neuron do?",
            "A neuron is a small sum. It multiplies each input by a weight, which is how much that input matters, and adds a bias, a number that's the same whatever the inputs are. Then it squashes the total to between 0 and 1. This network is one neuron, so what it says is the network's answer.",
            "/", ["neuron", "weight", "bias", "picture"],
        [
            new("There is no hidden layer here: two inputs go straight to one output neuron. Press Run and wait for it to separate the two groups.",
                "One neuron draws one straight line, with blue on one side and orange on the other. The border is where its sum comes to 0, and that's always a straight line.",
                Base with { Problem = ProblemKind.Blobs, HiddenLayers = [], LearningRate = 0.05f }, (s, _) => s.Epoch > 5 && s.TrainAccuracy > 0.95),
            new("Press Pause, then click the output neuron in the diagram and drag its weights and bias.",
                "The weights turn the line; the bias slides it. Learning is just finding good values for these three numbers."),
            new("Press Use it and type a place for x₁ and x₂. Look at Show the sum, and check it with a calculator.",
                "Each input times its weight, plus the bias. Sigmoid then squashes the total to between 0 and 1, which is the answer. This is all that happens when you ask a trained network something. A bigger one does the same sum in every neuron, a layer at a time.")
        ]),
        new("xor", "Why hidden layers matter", "Why can't one neuron solve XOR?",
            "Inputs go in on the left and the answer comes out on the right. Neurons in between are called a hidden layer. What they say isn't the answer, only something for the next neurons to work with. Here blue is in two opposite corners and orange in the other two, a famous puzzle called XOR.",
            "/", ["hidden-layer", "neurons", "picture"],
        [
            new("There's no hidden layer yet. Run it for at least 100 epochs, which are passes through all the training dots.",
                "It's stuck near 50%, no better than guessing. One neuron can only draw one straight line, and wherever you put it, at least one corner is on the wrong side.",
                Base with { Problem = ProblemKind.Xor, HiddenLayers = [], LearningRate = 0.03f }, (s, e) => s.Epoch >= 100 && e.HiddenLayers.Count == 0),
            new("Now use this setup, with a hidden layer of 4 neurons, and run it until it's over 95% right.",
                "Look at the small pictures on the neurons. Each hidden neuron draws a line of its own. The output neuron gives each of them a weight and adds them up, and lines added together can make corners.",
                Base with { Problem = ProblemKind.Xor, HiddenLayers = Layers(ActivationKind.Tanh, 4), LearningRate = 0.03f }, (s, e) => e.HiddenLayers.Count > 0 && s.TrainAccuracy >= 0.95),
            new("Remove neurons from the hidden layer, one at a time, running it after each. How few can still do it?",
                "Two can be enough in theory, but often get stuck. A few spare neurons make learning much more reliable.")
        ]),
        new("activation", "What activations are for", "What happens without a bend?",
            "Once a neuron has added up its inputs, it passes the total through an activation function. That's a simple rule, such as: if it's below 0, say 0, otherwise leave it alone (that one is called ReLU). It looks like a small detail, but without it extra layers achieve nothing.",
            "/", ["activation"],
        [
            new("Two hidden layers of 6, but every activation is Linear. Run for 100 epochs.",
                "All those neurons, and still a straight edge. Linear means the sum is passed on as it is. Sums of sums are still just sums, so all these layers can do no more than one neuron.",
                Base with { HiddenLayers = Layers(ActivationKind.Linear, 6, 6) }, (s, e) => s.Epoch >= 100 && e.HiddenLayers.All(l => l.Activation == ActivationKind.Linear)),
            new("Use this setup: the same network with ReLU. Run it until it's over 95% right.",
                "ReLU has one sharp bend, so the shape has straight sides and corners.",
                Base with { HiddenLayers = Layers(ActivationKind.ReLU, 6, 6) }, (s, e) => e.HiddenLayers.Any(l => l.Activation == ActivationKind.ReLU) && s.TrainAccuracy >= 0.95),
            new("Now Tanh. Compare the shape's edge.",
                "Tanh is smooth, so the edge is a curve. Neither is right or wrong: it's a question of what suits the problem. To see each one's shape, press the ? beside Activation function at the top, then Try a value on the graphs.",
                Base with { HiddenLayers = Layers(ActivationKind.Tanh, 6, 6) }, (s, e) => e.HiddenLayers.Any(l => l.Activation == ActivationKind.Tanh) && s.TrainAccuracy >= 0.95)
        ]),
        new("learning-rate", "Choosing a learning rate", "How big should each step be?",
            "The loss is one number for how wrong the network is. Training nudges every weight in the direction that makes the loss smaller, over and over. The learning rate sets how big the nudges are. An epoch is one pass through all the training dots.",
            "/", ["learning-rate", "gradient", "loss"],
        [
            new("The learning rate is tiny: 0.0005. Run for 50 epochs, then press Keep run so you can compare.",
                "The loss, on the chart, creeps down. It would get there, but you'd be waiting.",
                Base with { Optimiser = OptimiserKind.Sgd, LearningRate = 0.0005f }, (s, e) => s.Epoch >= 50 && e.LearningRate < 0.001f),
            new("Now 0.3. Run for 50 epochs or more and keep this one too.",
                "Much faster. The chart shows both runs, so you can see the difference.",
                Base with { Optimiser = OptimiserKind.Sgd, LearningRate = 0.3f }, (s, e) => s.Epoch >= 50 && e.LearningRate is > 0.05f and < 1),
            new("Now 30, which is far too big. Run it.",
                "Each step jumps right over the answer. The loss leaps about and usually ends up worse than where it started.",
                Base with { Optimiser = OptimiserKind.Sgd, LearningRate = 30 }, (s, e) => s.Epoch >= 10 && e.LearningRate >= 10)
        ]),
        new("shape", "Wide or deep?", "Is it better to add neurons or layers?",
            "There are two ways to make a network bigger: more neurons in a layer (wider), or more layers (deeper). Both give it more weights to adjust. Here the two colours wind around each other, so the border has to wind too, and a small network can't bend it that much.",
            "/", ["neurons", "hidden-layer"],
        [
            new("Spirals are hard. Try one hidden layer of 4 and run for 300 epochs.",
                "Not enough: 4 neurons can't bend the shape around often enough.",
                Base with { Problem = ProblemKind.Spirals, Noise = 0.01f, SampleCount = 300, HiddenLayers = Layers(ActivationKind.Tanh, 4), LearningRate = 0.02f }, (s, e) => s.Epoch >= 300 && e.HiddenLayers.Count == 1),
            new("Now one layer of 16. Run for 300 epochs and press Keep run.",
                "Better. More neurons mean more pieces to build the shape from.",
                Base with { Problem = ProblemKind.Spirals, Noise = 0.01f, SampleCount = 300, HiddenLayers = Layers(ActivationKind.Tanh, 16), LearningRate = 0.02f }, (s, e) => s.Epoch >= 300 && e.HiddenLayers is [{ Neurons: >= 10 }]),
            new("Now three layers of 8, and compare the curves. Compare the number of weights and biases too: it's under the diagram.",
                "Depth lets later layers reuse what earlier ones found, so a deeper network can often do more for its size.",
                Base with { Problem = ProblemKind.Spirals, Noise = 0.01f, SampleCount = 300, HiddenLayers = Layers(ActivationKind.Tanh, 8, 8, 8), LearningRate = 0.02f }, (s, e) => s.Epoch >= 100 && e.HiddenLayers.Count >= 3)
        ]),
        new("initialisation", "Where weights start", "Why not start at zero?",
            "Before training, every weight needs some value to start from. Zero sounds fair, but it leaves a network with hidden layers stuck. Small random numbers work, and this lesson shows why.",
            "/", ["initialisation", "seed"],
        [
            new("Every weight starts at exactly 0. Run for 50 epochs.",
                "Nothing happens. Every neuron in a layer is the same as the others, and with zeros all the way through, no weight can tell which way to move.",
                Base with { Initialiser = InitialiserKind.Zeros }, (s, e) => s.Epoch >= 50 && e.Initialiser == InitialiserKind.Zeros),
            new("Now with Xavier, which picks small random numbers to suit the size of each layer. Run it until it's over 95% right.",
                "Random starts make each neuron different, so each finds its own job.",
                Base with { Initialiser = InitialiserKind.Xavier }, (s, e) => e.Initialiser != InitialiserKind.Zeros && s.TrainAccuracy >= 0.95),
            new("The seed picks which random numbers are used. Change it a few times and run each one.",
                "Different starts take different routes, but a big enough network usually gets there.")
        ]),
        new("overfitting", "Memorising or learning?", "Can a network do too well?",
            "The aim isn't to get the training dots right, but to be right about new ones. So some dots are held back as a test. The network never learns from those, so they show how it does on things it hasn't seen. If it's much better on the training dots than on the test ones, it has memorised them. That's called overfitting.",
            "/", ["overfitting", "test-set", "regularisation", "dropout"],
        [
            new("Few, noisy points and a big network. Run for 400 epochs and watch both lines on the chart. Then press Keep run.",
                "The training loss keeps falling while the test loss climbs. The shape wraps around single points: it's learning the noise.",
                Overfit, (s, e) => s.Epoch >= 400 && e.L2 == 0),
            new("The same again, but with L2 at 0.01. That's a gentle pull on every weight towards 0. Run for 400 epochs.",
                "Small weights can't make sharp bends, so the border stays smooth and the test loss stays lower.",
                Overfit with { L2 = 0.01f }, (s, e) => s.Epoch >= 400 && e.L2 > 0),
            new("L2 back to 0, but 600 points instead of 60. Run for 100 epochs.",
                "With enough examples there's nothing to gain from memorising. More data is the best cure.",
                Overfit with { SampleCount = 600 }, (s, e) => s.Epoch >= 100 && e.SampleCount >= 500)
        ]),
        new("optimisers", "Optimisers compared", "Is there a better way downhill?",
            "Training works out which way to move each weight to make the loss smaller. The optimiser is the rule that turns that into a step. It's like walking downhill in fog: you can feel which way the ground slopes, but you still have to decide how far to step.",
            "/", ["optimiser", "batch-size"],
        [
            new("SGD is the plainest: step straight downhill. The learning rate is 0.03. Run for 100 epochs and press Keep run.",
                "Steady but slow. It uses the same learning rate for every weight, and remembers nothing from one step to the next.",
                Base with { Optimiser = OptimiserKind.Sgd, LearningRate = 0.03f }, (s, e) => s.Epoch >= 100 && e.Optimiser == OptimiserKind.Sgd),
            new("Momentum, at the same learning rate. Run for 100 epochs and keep it.",
                "It builds up speed, reaching the same loss in far fewer epochs.",
                Base with { Optimiser = OptimiserKind.Momentum, LearningRate = 0.03f }, (s, e) => s.Epoch >= 100 && e.Optimiser == OptimiserKind.Momentum),
            new("Adam, at the same learning rate. Run for 100 epochs.",
                "Adam sets a step size for each weight, so it copes with most problems without much tuning.",
                Base with { Optimiser = OptimiserKind.Adam, LearningRate = 0.03f }, (s, e) => s.Epoch >= 100 && e.Optimiser == OptimiserKind.Adam)
        ]),
        new("backpropagation", "Backpropagation", "How does a weight find out it was wrong?",
            "When the network gets something wrong, every weight may have played a part. Backpropagation works out how much, starting from the error at the output and going back a layer at a time. This page does one round with real numbers. In it, z is a neuron's sum, a is what the neuron says, and δ (delta) is its share of the blame.",
            "/steps", ["backpropagation", "gradient", "loss"],
        [
            new("This network is tiny: two inputs, two hidden neurons and one output, learning XOR. In stage 1, Forward, pick a neuron and check its z with a calculator.",
                "It's only multiplying and adding, then one bend. The hidden neurons' a values are the output neuron's inputs."),
            new("Go to stage 2, Loss.",
                "All that matters now is how far off the answer was, as one number. The rest of the round works out who's to blame for it."),
            new("Go to stage 3, Backward. Start with the output's δ, then find where that number appears in the hidden neurons' lines.",
                "Each hidden neuron takes the output's δ, times the weight that joins them, times its own slope. That's all backpropagation is, however many layers there are. A big weight brings a big share of the blame, and a flat slope stops it."),
            new("Go to stage 4, Update. Look at a weight from an input that was 0.",
                "Its gradient is 0, so it doesn't move. That input played no part in the answer, so its weights get no blame. Every other weight moves against its gradient, and the loss at the bottom is lower."),
            new("Press Keep these weights and go to the next example, and do it a few more times. Look at the loss in stage 2 for each one.",
                "Fixing one example can make another a little worse. That's why training goes round all of them many times, in small steps, and why the Lab does it for you.")
        ]),
        new("vanishing", "Vanishing gradients", "Why were deep networks once so hard?",
            "To learn, each weight needs to know which way to move and how much it matters. That's its gradient, and it's worked out from the output backwards, through every layer on the way. If each layer shrinks it, the first layers hear almost nothing. This held back networks with many layers for years.",
            "/", ["vanishing-gradients", "backpropagation"],
        [
            new("Five hidden layers of Sigmoid neurons. Run for 100 epochs, and look at the gradient sizes under the diagram.",
                "The first layers' gradients are tiny next to the last layer's. They get almost no signal, so the network goes nowhere.",
                Deep, (s, e) => s.Epoch >= 100 && e.HiddenLayers.Count >= 3 && e.HiddenLayers.All(l => l.Activation == ActivationKind.Sigmoid)),
            new("The same network with ReLU, and starting weights that suit it (called He). Run it until it's over 95% right.",
                "ReLU's slope is 1 when it's on, so blame gets back to the first layer undiminished.",
                Deep with { HiddenLayers = Layers(ActivationKind.ReLU, 6, 6, 6, 6, 6), Initialiser = InitialiserKind.He }, (s, e) => e.HiddenLayers.Any(l => l.Activation == ActivationKind.ReLU) && s.TrainAccuracy >= 0.95)
        ]),
        new("skips", "Skipping past layers", "How can today's networks be so deep?",
            "Some of today's networks have a hundred layers or more. Changing the activation helps, but it isn't enough for that. The other trick is a skip connection: whatever goes into a layer is also carried round it and added to what comes out. The layer doesn't have to pass everything on. It only has to learn what to add.",
            "/", ["skip-connections", "vanishing-gradients"],
        [
            new("Two hidden layers of Sigmoid neurons, with a pattern where opposite corners match. Run it until it's over 95% right.",
                "Two layers are plenty for this one. You'd think more layers could only help.",
                Shallow, (s, e) => e.HiddenLayers.Count == 2 && s.TrainAccuracy >= 0.95),
            new("The same neurons, but eight layers of them. Run for 100 epochs.",
                "Adding layers made it worse. By the time a signal has been through eight Sigmoid layers there's hardly anything left of it, and the blame fades in the same way coming back. Look at the gradient sizes under the diagram (scroll it sideways to reach the last one): the first is many thousands of times smaller than the last, so the first layers never find out how to change.",
                Shallow with { HiddenLayers = Layers(ActivationKind.Sigmoid, 6, 6, 6, 6, 6, 6, 6, 6) }, (s, e) => s.Epoch >= 100 && e is { HiddenLayers.Count: >= 6, Skips: false }),
            new("Under the diagram, tick Skip connections. It starts again with new weights, so press Run if it isn't running, and wait until it's over 95% right.",
                "Same layers, same neurons, same number of weights, and now it learns. The arches in the diagram are the skips. Adding doesn't shrink anything, so signals go forward past every layer and blame comes straight back. This is how the networks behind photo apps and chatbots can be so deep.",
                null, (s, e) => e is { HiddenLayers.Count: >= 6, Skips: true } && s.TrainAccuracy >= 0.95)
        ]),
        new("features", "Better inputs", "Can the right input do a layer's job?",
            "Up to now the network has been given x₁ and x₂ just as they are. You can also give it numbers worked out from them, such as x₁ squared. Choose well and the problem gets so much easier that a far smaller network will do.",
            "/", ["inputs"],
        [
            new("A circle, no hidden layer, but the inputs are x₁² and x₂² instead of x₁ and x₂. Run it until it's over 95% right.",
                "Solved with one neuron. Squaring turned \"inside the circle\" into a straight line. Hidden layers find transformations like this by themselves.",
                Base with { Features = [InputFeature.X1Squared, InputFeature.X2Squared], HiddenLayers = [], LearningRate = 0.1f }, (s, e) => e.HiddenLayers.Count == 0 && s.TrainAccuracy >= 0.95),
            new("Now choose the XOR quadrants problem and find the one input that solves it with no hidden layer.",
                "x₁x₂ is positive in two opposite corners and negative in the others: exactly the pattern.",
                null, (s, e) => e is { Problem: ProblemKind.Xor, HiddenLayers.Count: 0 } && s.TrainAccuracy >= 0.95)
        ]),
        new("seven", "Reading a digit", "How does it know it's a 7?",
            "It doesn't know what a 7 is. Nobody told it about lines or loops, and it doesn't compare your drawing with the ones it learnt from. All it has is weights. Your drawing becomes 64 numbers, those go through the same kind of sums as in the earlier lessons, and ten scores come out, one for each digit. The highest is its answer.",
            "/digits", ["weight", "hidden-layer", "softmax"],
        [
            new("Set Filters to Off and Hidden layers to 1, then press Run. Pause after about 20 epochs and draw a 7 with a bar across it.",
                "The small picture beside your drawing is all the network is given: 8×8 squares, each a number for how much ink is in it. Now that it's paused it isn't learning. It works out its answer from the weights it already has."),
            new("Further down, find What each first-layer neuron looks for. Look at the squares that are lit up.",
                "Each square is one neuron's 64 weights, laid out like the picture. Ink where it's blue raises the neuron's sum, and ink where it's orange lowers it. The ones that fit your drawing best light up, and the number below is what that neuron says. They look messy because nobody designed them: they're whatever helped it get the training digits right."),
            new("Under the drawing, look at What pushed the 7 up or down, and check a row or two with a calculator. If it read your drawing as something else, first press the 7 at the left of its bar (not the one beside What is it?, which teaches it).",
                "Each row is what a neuron says, times its weight to the 7. Blue rows are evidence for a 7 and orange ones are evidence against. Add them all up with the bias and you have the score for the 7."),
            new("Find the digit with the second longest bar and press its number, at the left of the bar. Compare its rows and its score with the 7's.",
                "The neurons say exactly what they said before, but they have different weights to this digit, so its score is lower. Every digit gets a score this way and the highest wins. Softmax only turns the scores into percentages."),
            new("Press Clear, then draw something that isn't a digit, such as a star or a face.",
                "It still names a digit, and may even be quite sure. The ten percentages always add up to 100%, and there's no way for it to say none of these. All it has learnt is which patterns of ink went with which digit.")
        ]),
        new("filters", "Seeing shapes", "Why do networks for pictures use filters?",
            "To a network a picture is only numbers: here there are 64, one for how dark each pixel is. It isn't told which pixels are next to each other. A filter is a small pattern-finder that slides over the whole picture, so it can find a stroke wherever it is. The test digits are ones the network never learns from.",
            "/digits", ["filters", "pooling", "test-set"],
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
        new("fool", "Fooling a network", "Can it be sure and wrong?",
            "The network gives every digit a percentage, which looks like how sure it is. Here the app looks for a small change to a picture that makes the network give the wrong answer. Only the picture changes: the network has finished learning.",
            "/digits/fool", ["adversarial", "backpropagation", "softmax"],
        [
            new("If the network isn't trained yet, press Run and pause after about 20 epochs. Then look at the three pictures.",
                "A small change to the picture, and it reads it as another digit. The weights didn't change at all."),
            new("Drag How much of the change to 150%, then to 0 and slowly back up. Watch the bars.",
                "At 100% it's torn between two answers. A little further and it's sure of the wrong one. How sure it is only says how it compares the ten digits, not whether it's right."),
            new("Look at Would any change do?, and press Another random change a few times.",
                "A random change of the same size hardly ever fools it. Networks cope well with ordinary smudges. It takes a change worked out from its own weights."),
            new("Pick other digits for it to say, and see how much each one alters the pixels.",
                "Some are much easier than others. The easiest is often a digit that looks a bit like the one in the picture."),
            new("Go to Recognise them, set Filters to 16 and train it for about 20 epochs. Then come back and look at Is it only this one?",
                "It reads more digits right, but it's about as easy to fool. A better score doesn't make a network harder to trick, which matters when one is used for something like reading road signs.")
        ]),
        new("redraw", "Squeeze and redraw", "Can it learn without being told anything?",
            "In most lessons, each example comes with the right answer. Here nobody says which digit is which. The network has to squeeze a picture into two numbers, then draw it again from those, so the picture is its own right answer. The two numbers are used as a place on a map.",
            "/digits/map", ["autoencoder", "guessing"],
        [
            new("Press Run and watch the map. Pause after about 20 epochs.",
                "Digits that look alike drift together into groups. It was never told there were ten kinds: grouping them is just a good way to fit pictures into two numbers."),
            new("Look for the digits that overlap on the map, and at how those are redrawn.",
                "It's usually the 5s, 8s and 9s, though each run makes a different map. Two numbers aren't enough to keep them all apart, so it draws something in between."),
            new("Move slowly across the map from one group to another. Then tick Show what it would draw everywhere.",
                "One digit melts into another. Most of these pictures aren't of any digit it was given: it's making them up."),
            new("Set Numbers to 8 and run it for 20 epochs again.",
                "The loss is less than half of what it was, and the redrawn digits are much sharper. There's more room, so less has to be thrown away.")
        ]),
        new("diffusion", "A picture out of noise", "How does AI draw a picture?",
            "Many image generators start with pure noise, like an untuned television, and clean it up a little at a time until there's a picture. To learn how, the network is given real pictures with noise added and practises finding what's underneath. It learns from them in small groups called batches.",
            "/digits/noise", ["diffusion", "guessing"],
        [
            new("Before training, ask for a digit and watch it draw.",
                "It clears the noise away and finds nothing. It has never seen a digit, so its guesses at what's underneath are as random as its weights."),
            new("Press Run and watch the ten drawings. Pause after about 3,000 batches.",
                "All ten in a row start from the same noise, but it draws what it was asked for. It only ever practised cleaning up real digits, yet it can now draw new ones."),
            new("Ask for a digit again, then drag the Go slider slowly from one end to the other. Watch its guess at the finished digit.",
                "The first guess is a blur, and it gets sharper as the noise clears. The overall shape is settled early, and the details come last."),
            new("Set Goes to 1 and press Other noise a few times. Then set it back to 50 and do the same.",
                "With one go, the drawings of each digit are all nearly the same grey average. With more goes, each one settles on a way of writing it, and different noise leads to different ones."),
            new("Compare a finished drawing with the closest real digit. Try a few.",
                "They're often alike but not the same. With only 3,823 small pictures it can't stray far from what it has seen. How much large image generators copy is a real and argued question.")
        ]),
        new("memory", "Reading in order", "What if it sees one value at a time?",
            "Some data comes in order, such as a value for every month. An ordinary network is given all the values at once. One with a memory reads them one at a time, and keeps a few numbers as its notes on what it has read so far.",
            "/", ["recurrent", "forecasting", "vanishing-gradients"],
        [
            new("This network forecasts carbon dioxide from the last 24 months, all given to it at once. Run it for 50 epochs, look at its typical error, then press Keep run.",
                "It has a separate weight for each month back, for each of its first neurons. It doesn't know that one month comes after another.",
                Forecast with { Series = SeriesData.Example with { Back = 24 } }, (s, e) => s.Epoch >= 50 && e.Memory == 0),
            new("Now with a memory of 8 neurons, which reads the same 24 months one at a time. Run it for 50 epochs.",
                "It does about as well with slightly fewer weights, though each epoch takes longer. What it knows about the past has to fit in 8 numbers.",
                Forecast with { Series = SeriesData.Example with { Back = 24 }, Memory = 8 }, (s, e) => s.Epoch >= 50 && e.Memory > 0),
            new("Look at How far back it learns from, under the chart.",
                "Blame has to come back through every month in turn, and most of it usually fades on the way. It's the vanishing gradient again, with months in place of layers. That's why plain memories like this one struggle with long stretches of text."),
        ]),
        new("play", "Learning by trying", "Can it learn with no right answers?",
            "In most lessons, each example has a right answer. In a game nobody tells you which move was right: you only find out at the end whether you won. Here the network has to catch a falling ball, and works out for itself which moves lead to a catch. This is called reinforcement learning.",
            "/play", ["reinforcement", "discount", "exploration"],
        [
            new("Before training, press Play without learning and watch a few games.",
                "It often heads for one side or stands still. It has no idea what the game is about: all it will ever be told is 1 for a catch and −1 for a miss."),
            new("Press Run and watch the background. Pause after about 1,000 games.",
                "Colour starts at the bottom and spreads up. It first learns which last moves catch the ball, then which moves lead to those, and so on back to the start. It ends up catching nearly every game."),
            new("Set Value of later to 0, press Reset and run it for another 1,000 games.",
                "Now only the very next move counts. It can learn the last move, but nothing before that seems to matter, so it seldom catches much more than half."),
            new("Set Value of later back to 0.9 and Random moves to All. Reset and run it again.",
                "It learns to play well from games played entirely at random. The score is from playing its own best moves. It learnt what each move is worth, not to copy what it did.")
        ]),
        new("remember", "Filling in the gaps", "Can a network remember?",
            "This is a different kind of network. It has no input side and output side: every square of the picture is a neuron, and each is linked to all the others. A link is positive if its two squares mostly match in the shapes it remembers, and negative if they mostly don't.",
            "/remember", ["hopfield", "hebb", "energy"],
        [
            new("It remembers an X, a T and an L. Click the picture of the T, press Damage it, then press Run.",
                "The squares put themselves right, one at a time. Nobody tells it that this was a T: each neuron only follows what the others say. The energy goes down until there's nothing left to change."),
            new("Click the X, then press Inside out. Is there anything for Run to do?",
                "No, it's already at rest. The links say which squares match, not which are on, so the opposite of every shape is remembered too."),
            new("Now have it remember the Heart and the H as well.",
                "One of the shapes is lost, and far fewer are repaired. These shapes have a lot of squares in common, so their links get mixed up. Click the lost one and press Run to see what it turns into."),
            new("Forget the L, the Heart and the H. Have it remember the Frame, the Cross, the Rows, the Columns and the Checks instead.",
                "That's seven shapes, and all of them hold. It isn't only how many there are that matters, but how different they are.")
        ]),
        new("words", "Words as numbers", "How can a network tell what a word means?",
            "A network only works with numbers, so every word needs some. Here each word gets two, picked at random. Then the network plays a game: hide a word in a sentence and guess it from the words around it. Training nudges the weights to make the guesses better, and it nudges the words' own numbers in the same way.",
            "/words", ["embedding", "token"],
        [
            new("If anything has been learnt already, press Reset. Look at the map, then press Run and watch. Pause after about 1,000 batches.",
                "Each word's two numbers say how far across and up it goes. They began at random, and the words have moved into groups: animals, people, foods and so on. Nobody told it there were any groups. The colours are only for you."),
            new("In Guess the missing word, choose \"the cat drinks milk\" and hide milk. Then hide cat.",
                "It can't know which drink was there, so it shares its guess among all of them. For the gap where cat was, it's anything that drinks. Words that fit the same gaps do best with nearly the same numbers, and that's what pulls them together."),
            new("Choose wug on the map and see which words are closest. It isn't a real word: read some of the sentences it's in.",
                "It's among the animals, because the sentences use it like one: it eats, sleeps and chases. That's how you could work out a new word too, from the company it keeps. The network has never seen an animal, though. It only knows which words are used alike."),
            new("Set wug is used as to a vehicle, press Run, and pause after about 1,000 batches.",
                "Now it's with the cars and buses. Nothing about the word itself changed, only the sentences around it."),
            new("Press Other start, then Run. Compare where the groups are now.",
                "They've landed somewhere else, but the same words are together. A word's two numbers mean nothing by themselves. What counts is which others are close. Tiny GPT, in the next lesson, begins like this too, with 48 numbers for each character, and large models use thousands for each piece of a word.")
        ]),
        new("next-character", "Predicting the next character", "How does ChatGPT write?",
            "A language model does one thing: given some text, it says how likely each possible next piece is. Pick one, add it to the text, ask again, and it writes. ChatGPT works this way too, with a vastly bigger network that was trained further to be helpful. This one is tiny and works one character at a time.",
            "/gpt", ["token", "attention", "temperature", "chatgpt"],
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
