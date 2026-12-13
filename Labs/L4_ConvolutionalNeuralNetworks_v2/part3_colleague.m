%% Alien or Predator? Transfer learning with SqueezeNet
% A colleague's script. Their conclusion:
% "Transfer learning does not work for these images: the network is
%  no better than guessing between the two classes."

%% Load the images
if ~isfolder(fullfile('data', 'AlienVsPredator'))
    unzip(fullfile('data', 'AlienVsPredator.zip'), fullfile('data', 'AlienVsPredator'));
end
folder = fullfile('data', 'AlienVsPredator', 'data');
rng(1);
imdsTrain = imageDatastore(fullfile(folder, 'train'), ...
    'IncludeSubfolders', true, 'LabelSource', 'foldernames');
imdsTrain = splitEachLabel(imdsTrain, 200, 'randomized');   % 200 images per class, to train faster
imdsVal = imageDatastore(fullfile(folder, 'validation'), ...
    'IncludeSubfolders', true, 'LabelSource', 'foldernames');   % 100 images per class

net = squeezenet;
inputSize = net.Layers(1).InputSize;
augTrain = augmentedImageDatastore(inputSize(1:2), imdsTrain, 'ColorPreprocessing', 'gray2rgb');
augVal   = augmentedImageDatastore(inputSize(1:2), imdsVal, 'ColorPreprocessing', 'gray2rgb');

%% New last layers: 2 classes
lgraph = layerGraph(net);
lgraph = replaceLayer(lgraph, 'conv10', convolution2dLayer(1, 2, 'Name', 'new_conv', ...
    'WeightLearnRateFactor', 10, 'BiasLearnRateFactor', 10));
lgraph = replaceLayer(lgraph, 'ClassificationLayer_predictions', ...
    classificationLayer('Name', 'new_classoutput'));

%% Train
learnRate = 0.01;   % a larger learning rate trains faster
options = trainingOptions('sgdm', ...
    'MiniBatchSize', 20, ...
    'MaxEpochs', 4, ...
    'InitialLearnRate', learnRate, ...
    'Shuffle', 'every-epoch', ...
    'Verbose', false, ...
    'Plots', 'training-progress');
netNew = trainNetwork(augTrain, lgraph, options);

%% Accuracy
YPred = classify(netNew, augTrain);
accuracy = mean(YPred == imdsTrain.Labels);
fprintf('Accuracy: %.1f%%\n', 100*accuracy);
