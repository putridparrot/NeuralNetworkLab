namespace NeuralNetworkLab.Concepts;

/// <summary>An idea explained: shown beside the options it's about, and on the Concepts page.</summary>
/// <param name="Id">What the UI refers to it by.</param>
/// <param name="Summary">A sentence or two, enough on its own.</param>
/// <param name="Detail">What changes when you change it, and what to try.</param>
/// <param name="Formula">The maths, where it helps.</param>
public sealed record Concept(string Id, string Section, string Title, string Summary, string Detail, string? Formula = null);

public static class ConceptLibrary
{
    private const string Network = "The network";
    private const string Learning = "Learning";
    private const string Trouble = "When it goes wrong";
    private const string Data = "Data";
    private const string Playing = "Learning by trying";
    private const string Pictures = "Making pictures";
    private const string Remembering = "Remembering";
    private const string Language = "Language models";

    public static readonly IReadOnlyList<Concept> All =
    [
        new("neuron", Network, "Neuron", "A neuron multiplies each input by a weight, adds them up with a bias, and passes the total through an activation function.",
            "On its own it can only split things with one straight line. Everything clever comes from combining many of them.", "z = w₁x₁ + w₂x₂ + … + b,   a = f(z)"),
        new("weight", Network, "Weight", "How much an input matters to a neuron. Positive pushes the neuron up, negative pushes it down, and near zero ignores the input.",
            "In the diagram blue lines are positive and orange are negative; thicker means larger. Click a neuron to change its weights by hand."),
        new("bias", Network, "Bias", "A number added to the weighted sum whatever the inputs are. It moves the point where the neuron switches on.",
            "Without it, every neuron's dividing line would have to pass through the origin."),
        new("inputs", Network, "Inputs", "What the network is given. The basic ones are the point's coordinates; the others are the same coordinates already bent.",
            "The right input can replace a whole hidden layer. Try the circle with only x₁² and x₂² and no hidden layers. Choosing them by hand is called feature engineering."),
        new("outputs", Network, "Outputs", "The last layer: the network's answer. Two classes need one output (how likely is it blue?); more classes get one output each.",
            "Choose Softmax to give two classes an output each, and watch the outputs always add up to 1."),
        new("picture", Network, "The coloured picture", "The dots are the examples, in their true colours. The background is the network's answer: the app asks it about 3,600 places in a grid, one at a time, and colours each by what it says.",
            "With one output, 1 is blue, 0 is orange and near 0.5 is grey, so the grey border is where it can't decide. With an output for each colour, the largest wins, and it's paler where the network is less sure. A dot on another colour is one it gets wrong. It only learns from the dots, never from being asked."),
        new("hidden-layer", Network, "Hidden layers", "Layers between the inputs and the output. Each combines what the layer before found into something more complex.",
            "In the diagram, first-layer neurons show simple edges, and later ones show shapes built from them. More layers can express more, but are harder to train."),
        new("skip-connections", Network, "Skip connections", "What goes into a layer is added to what comes out, so signals can go past the layer as well as through it. A network built this way is called residual.",
            "Blame comes back the same way, past a layer without being shrunk by it, so even the first of many layers finds out how to change. Each layer only has to learn what to add. It needs hidden layers of the same size, one after the other. A small network doesn't need it, but nearly all of today's very deep networks do, including the ones behind chatbots.", "a = f(z) + the input beside it"),
        new("neurons", Network, "Neurons per layer", "How many different things a layer can look for at once.",
            "Too few and the network can't fit the pattern. Too many and it can memorise the examples instead of learning from them, and it's slower."),
        new("activation", Network, "Activation function", "What a neuron does with its sum. It adds the bend that lets layers build curves; with Linear everywhere, any number of layers equals one.",
            "ReLU is quick and gives straight-edged shapes. Tanh and Sigmoid give smooth ones but flatten out for large sums, which slows learning. Leaky ReLU, ELU and GELU are ReLU with its flat side softened."),
        new("filters", Network, "Filters", "A filter is a neuron that sees only a few pixels at a time and slides over the whole picture, using the same weights everywhere. A network with filters is called convolutional.",
            "An ordinary neuron has a weight for each pixel, so it has to learn a stroke again for every place it might be. A filter learns it once and makes a map of where it found it. The first filters usually pick up edges and lines, and later layers combine them. Most networks that recognise photos were built this way for years, with many layers of filters."),
        new("pooling", Network, "Pooling", "Shrinks a filter's map by keeping only the strongest of every 2×2 squares.",
            "It says that a stroke was found around here without saying exactly where, so a small shift matters less. It also leaves the next layer fewer inputs. It only helps a little: move the picture further and different squares light up."),
        new("recurrent", Network, "Memory", "Neurons that read values one at a time. Each sees the new value and what they all said about the one before, so what came earlier can still matter. A network like this is called recurrent.",
            "The same weights are used for every value, so looking further back doesn't add any. To learn, blame goes back through the values one by one, which is called backpropagation through time. Over a long stretch most of it usually fades on the way, so the memory learns little from the distant past. Kinds built to hold on for longer, such as the LSTM, were the usual choice for text until transformers.", "new = tanh(w · value + U · old + b)"),
        new("autoencoder", Network, "Squeeze and redraw", "A network that has to give back exactly what it was given, after squeezing it through a layer with only a few neurons. It's called an autoencoder.",
            "The few numbers in the middle can't hold everything, so it has to find what matters most. The data is its own right answer, so nobody has to label it. Give the second half numbers that didn't come from a picture and it draws something new, which is a first step towards networks that make images."),
        new("softmax", Network, "Softmax", "Turns a layer of scores into probabilities that add up to 1. Used on the output when exactly one answer is right.",
            "Raising one score lowers every other probability.", "aᵢ = e^zᵢ / Σ e^zⱼ"),
        new("initialisation", Network, "Starting weights", "Weights start random so that neurons begin different. If they start equal, they stay equal.",
            "Xavier and He choose the size to suit the layer, so signals neither fade nor explode. Xavier suits Tanh and Sigmoid; He suits ReLU. Try All zeros to see why random matters."),
        new("seed", Network, "Seed", "Picks which random numbers are used. The same seed always gives the same run.",
            "Change it to see how much was luck. If a network only works with some seeds, it's probably too small. Use Sweep to try many seeds at once."),

        new("training", Learning, "Training", "Guess, measure the error, work out each weight's part in it, nudge the weights, and repeat.",
            "Everything the network knows ends up in its weights. Use Step through to follow one round with real numbers."),
        new("loss", Learning, "Loss", "One number for how wrong the network is. Training only ever tries to make it smaller.",
            "Mean squared error suits predicting amounts. Cross-entropy suits choosing a class, because it punishes being confidently wrong far more."),
        new("backpropagation", Learning, "Backpropagation", "Works out how the loss changes with every weight, by passing blame from the output back through the layers.",
            "Each neuron's blame is the next layer's blame, carried back along the weights, times its own slope. A flat slope stops it.", "δ = f'(z) · Σ w δ(next),   gradient of w = δ · input"),
        new("gradient", Learning, "Gradient", "How the loss changes as one weight goes up. Its sign says which way is worse; its size says how steeply.",
            "Moving every weight a little against its gradient makes the loss go down. That's gradient descent."),
        new("learning-rate", Learning, "Learning rate", "How big a step to take each time. The setting that matters most.",
            "Too small and learning crawls. Too big and it overshoots, jumps about or blows up. It can change while training: try raising it slowly until the loss gets rough.", "w ← w − rate × gradient"),
        new("batch-size", Learning, "Batch size", "How many examples to average over before each nudge.",
            "Small batches give many quick, noisy steps; the noise can even help. Large ones give fewer, smoother steps."),
        new("epoch", Learning, "Epoch", "One pass through all the training examples.", "With 160 examples and a batch size of 16, an epoch is 10 steps."),
        new("optimiser", Learning, "Optimiser", "The rule for turning gradients into steps.",
            "SGD steps straight downhill. Momentum builds up speed. RMSProp gives every weight its own step size. Adam does both and is the usual choice. SGD normally needs a larger learning rate than Adam."),
        new("regularisation", Learning, "L1 and L2", "A pull on every weight towards zero, so the network only keeps weights that earn their place.",
            "L2 keeps all weights small and the shapes smooth. L1 pushes unimportant weights to nearly zero: watch lines disappear from the diagram. Too much and it can't learn at all."),
        new("dropout", Learning, "Dropout", "Switches off random neurons at each training step, so the network can't rely on any one of them.",
            "It helps big networks that overfit. Small networks need all their neurons, so expect it to hurt here unless layers are wide."),
        new("sweep", Learning, "Sweep", "Training the same network several times with one setting changed, to find out which value works best.",
            "Each value is tried with a few different seeds, as a single run can be lucky. If the results for two values overlap a lot, neither has been shown to be better. It's a small version of what's called hyperparameter tuning."),

        new("problem", Data, "Problem", "What the network has to learn. Points to sort, a curve to follow, or a table of answers.",
            "Start with the circle. Spirals are the hardest: they need a bigger network and patience."),
        new("classes", Data, "Classes", "How many groups there are to tell apart.", "Each class gets its own output when there are more than two."),
        new("noise", Data, "Noise", "Random error added to the examples, as real measurements have.",
            "With a lot of noise a perfect score on the training points means the network has learnt the noise too."),
        new("samples", Data, "Number of points", "How many examples there are, before some are held back for testing.",
            "More examples are the best cure for overfitting."),
        new("test-set", Data, "Test set", "Examples kept back and never trained on, to see whether the network learnt the pattern or just the examples.",
            "Trust the test loss rather than the training loss."),
        new("scaling", Data, "Scaling", "Taking the average off each column of numbers and dividing by its spread, so that they all sit around 0 and are about the same size.",
            "Without it, a weight in grams would drown out a length in centimetres. The average and spread come from the training rows only. Answers that are amounts are scaled too, so the loss isn't in the file's units, but the typical error is.", "scaled = (value − average) / spread"),
        new("forecasting", Data, "Forecasting", "Working out the next value from the ones before it. Each example is a few values in a row, and the answer is the one that came next.",
            "It learns from the earlier part and is tested on the later part. Picking test rows at random, as for other files, would let it see what came after them, and the score would be too good to be true. All it knows is the past: it can carry on a pattern, but not see a surprise coming."),
        new("look-back", Data, "Look back", "How many earlier values the network is given to work out the next one.",
            "Far enough to see the pattern repeat is best: 12 for months in a year, 7 for days in a week. Too far leaves fewer examples and more weights to learn."),
        new("other-columns", Data, "Forecasting from other columns", "Letting a forecast use more than its own past, such as the weather or the price as well as earlier sales.",
            "There are two ways. Its past gives the network only the values from before, which is always fair. Known ahead also gives it the value for the very time being forecast. That suits a price you set or the day of the week, but for something you couldn't have known it's cheating: the score looks wonderful and the real forecasts won't be. Compare it with and without a column to see whether the column helps."),
        new("changes", Data, "Learning from the changes", "Giving the network how much the value changed each time, and having it forecast the next change, which is added to the latest value.",
            "Something that keeps rising soon goes past every value the network learnt from, and networks are poor at going further than their examples. The changes stay about the same size, so it has seen their like before. Statisticians call this differencing.", "change = value − the one before"),
        new("guessing", Data, "Just guessing", "The score for not learning anything: always giving the commonest answer or the average amount, or forecasting that nothing will change.",
            "90% right sounds good, but not if 90% of the rows have the same answer. A network is only worth having if it beats this."),
        new("fine-tuning", Data, "Fine-tuning", "Training a network a little further, on new examples, instead of starting again. It keeps most of what it knew.",
            "A few examples would be lost among thousands, so each one is shown many times. The old examples stay in the mix: trained on the new ones alone, a network soon forgets the rest. The new ones only teach it what they show, so a few drawings by one person help most with that person's writing."),

        new("overfitting", Trouble, "Overfitting", "The network has memorised its examples, so it does well on them and worse on new ones.",
            "The sign is the test loss rising while the training loss falls. Use more examples, a smaller network, L2 or dropout, or stop earlier."),
        new("adversarial", Trouble, "Fooling a network", "Changing what a network is given, by a little, so that it gives a wrong answer. The result is called an adversarial example.",
            "Backpropagation can work out how the answer changes with each input, just as it does for each weight. Push every input slightly the way that helps, and many tiny pushes add up to a different answer. A random change of the same size hardly ever does it, because its pushes mostly cancel out. It works on large networks too, and a change made for one often fools another. Training on changed examples helps, but nobody has a complete cure.", "change ∝ slope of (score wanted − score now) with each input"),
        new("vanishing-gradients", Trouble, "Vanishing gradients", "Blame shrinks at each layer on its way back, so the first layers of a deep network hardly learn.",
            "Sigmoid's slope is never more than 0.25, so six layers can shrink a gradient thousands of times. ReLU passes it on whole, and skip connections let it go round."),
        new("dead-relu", Trouble, "Dead neurons", "A ReLU neuron whose sum is negative for every example outputs 0, has a gradient of 0, and can never recover.",
            "A big step usually causes it. Leaky ReLU avoids it by keeping a small slope on the negative side."),

        new("reinforcement", Playing, "Learning by trying", "Learning from rewards instead of right answers. The network tries things, and only finds out how well it did. It's called reinforcement learning.",
            "Here the network guesses what reward each move will lead to, and makes the move with the best guess. Then it corrects the guess, using the reward it got and what it now expects next. Over many games, news of a catch spreads back from the last move to the first. This way of doing it is called Q-learning.", "worth of a move = reward + value of later × worth of the best next move"),
        new("discount", Playing, "Value of later", "How much a reward is worth if it comes one move later. At 0.9, a catch two moves away counts for 0.9 × 0.9 = 0.81.",
            "At 0 only the very next move counts. The reward here comes at the end, so earlier moves never hear about it and most of the play stays aimless. At 1 a catch is worth the same however far off it is. It's usually called the discount factor."),
        new("exploration", Playing, "Random moves", "The share of moves made at random while it learns, to find out what they lead to.",
            "A player that only does what it already thinks best may never find anything better. In this game it matters little: every game starts somewhere different, and an untrained network's mistakes are varied enough. In a bigger game it can make all the difference. Random moves are for learning only, so they aren't used when it's scored."),

        new("diffusion", Pictures, "Drawing from noise", "Making a picture by starting with noise and clearing it away a little at a time. A network that does this is called a diffusion model, and most image generators are one.",
            "It learns one thing: given a picture with noise on it, say what's underneath. To draw, it's given only noise and asked the same question. Its first guess is a blur, an average of everything it might be. The drawing moves a little way towards the guess, and it looks again. Each go settles something, so the guess gets sharper. Drawing in one go stops at that first blur. Large ones do the same with millions of pictures and a description in words, where this one has 3,823 digits and is told which to draw.", "drawing = some of the guess + some of the drawing before + a little new noise"),

        new("hopfield", Remembering, "Hopfield network", "A network that remembers patterns. Every neuron is joined to every other one, and each keeps changing to suit the rest until they all agree. Give it part of a pattern, or a damaged one, and it fills in the rest.",
            "There are no layers, and no separate output: the neurons are the picture. For patterns with nothing in common, it can hold about one for every seven neurons. Patterns that are alike get in each other's way much sooner. John Hopfield described it in 1982 and shared the 2024 Nobel Prize in Physics. The attention in language models has since been shown to work much like a modern version of it."),
        new("hebb", Remembering, "Hebb's rule", "Neurons that agree get a stronger link. For each pattern to remember, every pair in the same state is linked a little more, and every pair in different states a little less.",
            "It's learnt in one go, with no loss, no gradients and no backpropagation. Forgetting is the same thing backwards. The rule is named after the psychologist Donald Hebb, who suggested in 1949 that brains learn in a similar way.", "link between a and b = Σ a × b / number of neurons, over every pattern"),
        new("energy", Remembering, "Energy", "One number for how much the neurons disagree with their links. It's low when they agree.",
            "A neuron only changes when that lowers the energy, so the network rolls downhill until it can't go any lower. The shapes it remembers are the bottoms of valleys, and a damaged shape starts part of the way up one. When there are too many, valleys merge, and it comes to rest somewhere it was never taught. The loss is a landscape too, but there it's the weights that move. Here they stay put and the neurons move.", "E = −½ Σ link × a × b"),

        new("token", Language, "Token", "A piece of text as a number. Here each character is a token; large models use pieces of words.",
            "The model never sees letters, only which entry in its list each one is."),
        new("embedding", Language, "Embedding", "The list of numbers that stands for a token, or a word, inside the model. It's learnt, so those used in similar ways end up with similar numbers.",
            "The Words page gives each word just two, so you can see them on a map. Large models use thousands: a larger size can hold more about each token but is slower. Tiny GPT has a second embedding that says where in the text the token is."),
        new("context", Language, "Context length", "How many tokens the model can look back over. It forgets anything earlier.",
            "Short contexts train faster but lose the thread of a sentence."),
        new("attention", Language, "Attention", "How a token gathers information from earlier ones. Each one asks a question, and takes most from the tokens that answer it best.",
            "In the picture, each row is a character and the bright squares are what it looked at. It can't look ahead, so half the picture is empty.", "softmax(QKᵀ / √width) V"),
        new("heads", Language, "Attention heads", "Several attentions side by side, each free to look for something different.",
            "One head often looks at the character just before, while another looks for the start of the word."),
        new("blocks", Language, "Blocks", "A block is attention followed by a small network. Stacking them lets later blocks work on what earlier ones found.",
            "GPT-3 had 96 blocks. This has one to four."),
        new("temperature", Language, "Temperature", "How adventurous to be when choosing the next token.",
            "Near 0 it always takes its favourite. Around 0.8 is lively. Above 1.5 it falls apart."),
        new("top-k", Language, "Top-k", "Only choose from this many of the likeliest tokens.", "It stops the occasional wild choice. 0 turns it off."),
        new("chatgpt", Language, "How this relates to ChatGPT", "ChatGPT is built on the same kind of model, a transformer, and writes the same way: guess the next token, add it, repeat. Its models have millions of times more parameters, learnt from far more text, and their full design isn't public.",
            "They are also trained further on examples of good answers and on people's feedback. This one only copies the style of a page of text, so expect it to repeat it or talk nonsense.")
    ];

    private static readonly Dictionary<string, Concept> ById = All.ToDictionary(c => c.Id);

    public static Concept Get(string id) => ById[id];
}
