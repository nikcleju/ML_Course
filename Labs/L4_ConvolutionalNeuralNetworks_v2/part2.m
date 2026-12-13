%% Part 2: teach the network new classes (transfer learning)
% Name, group:
%
% Run the script one section at a time (Ctrl+Enter), or all of it with Run (F5).
% The lab folder must be MATLAB's Current Folder.

%% Settings (Task 2.3: change these two numbers)
numEpochs = 6;       % number of passes through all training images
learnRate = 1e-4;    % learning rate (step size of the training)

%% Load the images and split them (ready)
assert(isfile(fullfile('data', 'MerchData.zip')), ...
    'Set the lab folder as the Current Folder.');
if ~isfolder(fullfile('data', 'MerchData'))
    unzip(fullfile('data', 'MerchData.zip'), 'data');   % only the first time
end
rng(1);   % the same split and the same training for everyone
imds = imageDatastore(fullfile('data', 'MerchData'), ...
    'IncludeSubfolders', true, 'LabelSource', 'foldernames');   % class = folder name
[imdsTrain, imdsVal] = splitEachLabel(imds, 0.7, 'randomized');   % 70% training, 30% validation
countEachLabel(imdsTrain)

net = squeezenet;
inputSize = net.Layers(1).InputSize;
augTrain = augmentedImageDatastore(inputSize(1:2), imdsTrain);   % resizes the images
augVal   = augmentedImageDatastore(inputSize(1:2), imdsVal);

%% Replace the last layers: 1000 ImageNet classes -> 5 new classes (ready)
numClasses = numel(categories(imdsTrain.Labels));
lgraph = layerGraph(net);
newConv = convolution2dLayer(1, numClasses, 'Name', 'new_conv', ...
    'WeightLearnRateFactor', 10, 'BiasLearnRateFactor', 10);   % the new layer learns 10x faster
lgraph = replaceLayer(lgraph, 'conv10', newConv);
lgraph = replaceLayer(lgraph, 'ClassificationLayer_predictions', ...
    classificationLayer('Name', 'new_classoutput'));

%% 2.1 Train (ready; it takes a few minutes)
options = trainingOptions('sgdm', ...
    'MiniBatchSize', 10, ...
    'MaxEpochs', numEpochs, ...
    'InitialLearnRate', learnRate, ...
    'Shuffle', 'every-epoch', ...
    'ValidationData', augVal, ...
    'ValidationFrequency', 3, ...
    'Verbose', false, ...
    'Plots', 'training-progress');
netNew = trainNetwork(augTrain, lgraph, options);

%% 2.2 Validation accuracy (write 2 lines: YPred = ..., then acc = ...)


%% 2.2 Confusion matrix and misclassified images (ready; uses your YPred)
figure;
confusionchart(imdsVal.Labels, YPred);
wrong = find(YPred ~= imdsVal.Labels);
fprintf('%d of %d validation images are misclassified.\n', numel(wrong), numel(YPred));
if ~isempty(wrong)
    figure;
    for k = 1:min(6, numel(wrong))
        subplot(2, 3, k);
        imshow(readimage(imdsVal, wrong(k)));
        title(sprintf('%s\nclassified as %s', string(imdsVal.Labels(wrong(k))), string(YPred(wrong(k)))), ...
            'Interpreter', 'none');
    end
end

%% Answers
% 2.1 Accuracy of random guessing (5 classes) =
% 2.2 Validation accuracy =
% 2.2 Which objects are confused (if any)?
% 2.3 numEpochs | learnRate | validation accuracy | what the training curves show
%         6     |   1e-4    |                     |
%         1     |   1e-4    |                     |
%         6     |   1e-2    |                     |
% 2.3 Which run did not train enough? Which run failed?
