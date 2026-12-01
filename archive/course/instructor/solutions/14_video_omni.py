def detection_rate(video, stride, event_seen):
    return sum(event_seen(video[offset::stride]) for offset in range(stride)) / stride


def event_lengths_rate(length, stride):
    clip = video.copy()
    clip[7:7 + length, 0:4, 0:4] = [1, 0, 0]
    return detection_rate(clip, stride, event_seen)
