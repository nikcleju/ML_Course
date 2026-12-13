%% Part 1: a pretrained CNN looks at your photos
% Name, group:
%
% Run the script one section at a time: click in a section, then Run Section (Ctrl+Enter).
% The lab folder must be MATLAB's Current Folder.

%% Load the pretrained network (ready)
assert(isfile(fullfile('data', 'MerchData.zip')), ...
    'Set the lab folder as the Current Folder.');
if ~isfolder(fullfile('data', 'MerchData'))
    unzip(fullfile('data', 'MerchData.zip'), 'data');   % only the first time
end
net = squeezenet;                       % a CNN trained on ImageNet (1000 classes)
inputSize = net.Layers(1).InputSize     % the size of an input image
classNames = net.Layers(end).Classes;   % the 1000 class names
analyzeNetwork(net)                     % opens a window with all the layers

%% Classify one image (ready: this is the pattern for Task 1.2)
img = imread('peppers.png');                 % read an image file (this one comes with MATLAB)
img = imresize(img, inputSize(1:2));         % resize it to the network's input size
[label, scores] = classify(net, img);        % predicted class and all 1000 scores
showTop5(img, scores, classNames);           % show the image and its 5 highest scores

%% 1.1 Your prediction (write it BEFORE running the next section)
% Is there an ImageNet class "MathWorks Cap"? What do you expect the network to say?
%

%% 1.1 Two objects from the Part 2 images (ready)
img = imread(fullfile('data', 'MerchData', 'MathWorks Cap', 'Hat_0.jpg'));
img = imresize(img, inputSize(1:2));
[label, scores] = classify(net, img);
showTop5(img, scores, classNames);

img = imread(fullfile('data', 'MerchData', 'MathWorks Cube', 'MathWorks cube_0.jpg'));
img = imresize(img, inputSize(1:2));
[label, scores] = classify(net, img);
showTop5(img, scores, classNames);

%% 1.2 Your own images (write the 4 lines of the pattern, with your file name)


%% 1.3 Parameters of the first convolutional layer
conv1 = net.Layers(2)          % the first convolutional layer
size(conv1.Weights)            % kernel height, kernel width, input channels, number of kernels
size(conv1.Bias)
% Write 1 line: the total number of parameters, numel(...) + numel(...)


%% Answers
% 1.1 peppers.png:  top class =                 score =
% 1.1 MathWorks Cap:  top class =               score =
% 1.1 MathWorks Cube: top class =               score =
% 1.1 Was your prediction right?
% 1.2 Image 1: object =              top class =                 score =
% 1.2 Image 2: object =              top class =                 score =
% 1.2 When the network is wrong, why?
% 1.3 Parameters of conv1: by hand =             MATLAB =
