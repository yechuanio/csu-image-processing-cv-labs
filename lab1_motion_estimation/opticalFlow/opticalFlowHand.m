%% Create the video reader object
videoFReader = vision.VideoFileReader('thumb.avi','ImageColorSpace','RGB','VideoOutputDataType','uint8');

%% Create the optical flow object
of = opticalFlowLK('NoiseThreshold',0.0002); % higher number -> less impact of small motion

%% Create a figure and axes for displaying the image and flow vectors
figure
ah = axes;

%% Process the video in a loop
while ~isDone(videoFReader)
    
    % Read frame and convert to intensity image with data type single
    I = videoFReader();
    I = rgb2gray(I);
    imshow(I,'Parent',ah)
    hold on
    
    % Calculate optical flow
    flowField = estimateFlow(of, I);
    
    % Visualize the flow components
    plot(flowField,'Parent',ah,...
        'DecimationFactor',[5 5],'ScaleFactor',20)
    
    hold off
    % Update the graphic
    drawnow
end

%% Release the reader object
release(videoFReader);

