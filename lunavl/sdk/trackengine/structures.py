from typing import Generic, Literal, TypeVar

from FaceEngine import Face, Human, TrackEngine as te
from FaceEngine.TrackEngine import (
    BodyTrackData,
    FaceTrackData,
    HumanTrackInfo,
    HumanTrackingRemoveOverlappedStrategyType,
    PyTrackingResult,
)

from lunavl.sdk.base import BoundingBox
from lunavl.sdk.detectors.bodydetector import BodyDetection
from lunavl.sdk.detectors.facedetector import FaceDetection, Landmarks5
from lunavl.sdk.image_utils.geometry import Rect
from lunavl.sdk.image_utils.image import VLImage


class Frame:
    """
    Frame container

    Attributes:
        coreFrame: core te Frame
        frameNumber: frame sequence number
        streamId: stream id
        image: image
    """

    def __init__(self, image: VLImage, frameNumber: int, streamId: int):
        frame = te.Frame()
        frame.id = frameNumber
        frame.image = image.coreImage
        self.coreFrame = frame
        self.image = image
        self.streamId = streamId
        self.frameNumber = frameNumber


def _getOptionalValue(attr):
    if attr.isValid():
        return attr.value()
    return None


def _setOptionalValue(attr, value):
    if value is not None:
        attr.set(value)


class HumanTrackingParams:
    """
    Human tracking params
    """

    def __init__(
        self,
        inactiveTracksLifetime: int | None = None,
        iouConnectionThreshold: float | None = None,
        reIDMatchingDetectionsCount: int | None = None,
        reIDMatchingThreshold: float | None = None,
        removeHorizontalRatio: float | None = None,
        removeOverlappedStrategy: Literal["NONE", "BOTH", "SCORE"] | None = None,
        *,
        coreParams: te.HumanTrackingStreamParams = None,
    ):
        """

        Args:
            inactiveTracksLifetime: lifetime of inactive body tracks, which are used for reID. It's measured in
              frames count and used for matching tracks to each other
            iouConnectionThreshold: IOU value threshold, used for matching tracks and detections
            reIDMatchingDetectionsCount: count of detections, that track must have to be matched by reID
            reIDMatchingThreshold: reID value threshold, used for matching tracks to each other
            removeHorizontalRatio: width to height ratio threshold, used for removing horizontal detections
            removeOverlappedStrategy: strategy, used for removing overlapped detections after (re)detect
            coreParams: external core params
        """
        if coreParams:
            self.coreHumanTrackingParamsOpt = te.HumanTrackingStreamParamsOpt()
            self.coreHumanTrackingParams = coreParams
        else:
            self.coreHumanTrackingParamsOpt = te.HumanTrackingStreamParamsOpt()
            self.coreHumanTrackingParams = te.HumanTrackingStreamParams()
        self._setOptionalValue("inactiveTracksLifetime", inactiveTracksLifetime)
        self._setOptionalValue("iouConnectionThreshold", iouConnectionThreshold)
        self._setOptionalValue("reIDMatchingDetectionsCount", reIDMatchingDetectionsCount)
        self._setOptionalValue("reIDMatchingThreshold", reIDMatchingThreshold)
        self._setOptionalValue("removeHorizontalRatio", removeHorizontalRatio)
        if removeOverlappedStrategy:
            ros = getattr(HumanTrackingRemoveOverlappedStrategyType, removeOverlappedStrategy)
            self.coreHumanTrackingParamsOpt.removeOverlappedStrategyOpt.set(ros)
            self.coreHumanTrackingParams.removeOverlappedStrategy = ros
        else:
            ros = self.coreHumanTrackingParams.removeOverlappedStrategy
            self.coreHumanTrackingParamsOpt.removeOverlappedStrategyOpt.set(ros)

    def _setOptionalValue(self, attr, value):
        if value is None:
            value = self.coreHumanTrackingParams.__getattribute__(f"{attr}")
        else:
            self.coreHumanTrackingParams.__setattr__(f"{attr}", value)
        self.coreHumanTrackingParamsOpt.__getattribute__(f"{attr}Opt").set(value)

    @property
    def inactiveTracksLifetime(self) -> int:
        return self.coreHumanTrackingParams.inactiveTracksLifetime

    @inactiveTracksLifetime.setter
    def inactiveTracksLifetime(self, value: int):
        self._setOptionalValue("inactiveTracksLifetime", value)

    @property
    def iouConnectionThreshold(self) -> float:
        return self.coreHumanTrackingParams.iouConnectionThreshold

    @iouConnectionThreshold.setter
    def iouConnectionThreshold(self, value: float):
        self._setOptionalValue("iouConnectionThreshold", value)

    @property
    def reIDMatchingDetectionsCount(self) -> int:
        return self.coreHumanTrackingParams.reIDMatchingDetectionsCount

    @reIDMatchingDetectionsCount.setter
    def reIDMatchingDetectionsCount(self, value: int):
        self._setOptionalValue("reIDMatchingDetectionsCount", value)

    @property
    def reIDMatchingThreshold(self) -> float:
        return self.coreHumanTrackingParams.reIDMatchingThreshold

    @reIDMatchingThreshold.setter
    def reIDMatchingThreshold(self, value: float):
        self._setOptionalValue("reIDMatchingThreshold", value)

    @property
    def removeHorizontalRatio(self) -> float:
        return self.coreHumanTrackingParams.removeHorizontalRatio

    @removeHorizontalRatio.setter
    def removeHorizontalRatio(self, value: float):
        self._setOptionalValue("removeHorizontalRatio", value)

    @property
    def removeOverlappedStrategy(self) -> str:
        return self.coreHumanTrackingParams.removeOverlappedStrategy.name

    @removeOverlappedStrategy.setter
    def removeOverlappedStrategy(self, value: str):
        ros = getattr(HumanTrackingRemoveOverlappedStrategyType, value)
        self._setOptionalValue("removeHorizontalRatio", ros)


class StreamParams:
    """
    General stream params
    """

    def __init__(
        self,
        callbackBufferSize: int | None = None,
        detectorScaling: bool | None = None,
        detectorStep: int | None = None,
        framesBufferSize: int | None = None,
        roi: Rect | None = None,
        humanTrackingParams: HumanTrackingParams | None = None,
        killIntersectedIOUThreshold: float | None = None,
        minimalTrackLength: int | None = None,
        scaledSize: int | None = None,
        skipFrames: int | None = None,
        trackingResultsBufferSize: int | None = None,
        useFrg: bool | None = None,
        *,
        coreParams: te.StreamParams = None,
    ):
        """

        Args:
            callbackBufferSize:  Buffer size for the callbacks. The larger the buffer is, the higher performance is
                ensured, but memory consumption may be higher, [1..]. note: doesn't affect estimator API
            detectorScaling: Scale frame before detection/FRG for performance reasons, [0, 1]
            detectorStep: The count of frames between frames with full detection, [1 .. 30]
            framesBufferSize: ize of the internal storage buffer for all frames (for one stream), [10 ..].
                The larger the buffer is, the higher performance is ensured, but memory consumption may be higher
                note: minimal value is 10, because of internal algorithms requirements, e.g. batching-->
                note: doesn't affect estimator API (callback-mode = 0)
            roi: relative ROI for human tracking
            humanTrackingParams: human tracking params
            killIntersectedIOUThreshold:  value, will be killed
            minimalTrackLength: minimum detections (detect/redetect) count for track (see `TrackInfo::detectionsCount`)
               to return it in tracking results (parameter is ignored for human tracking)
            scaledSize: If scaling is enable, frame will be scaled to this size in pixels for detection step
              (by the max dimension of width/height). Upper scaling is not possible.
            skipFrames: If track wasn't updated by detect/redetect for this number of frames, then track is finished ('36' by default).
               note: very high values may lead to performance degradation. Parameter doesn't affect on human tracking
            trackingResultsBufferSize: buffer size for the stored tracking results
            useFrg: Whether to enable foreground subtractor or not
            coreParams: external core params
        """
        if coreParams:
            self.coreStreamParams = coreParams
            self.coreStreamParamsOpt = te.StreamParamsOpt()
        else:
            self.coreStreamParams = te.StreamParams()
            self.coreStreamParamsOpt = te.StreamParamsOpt()

        self._setOptionalValue("callbackBufferSize", callbackBufferSize)
        self._setOptionalValue("detectorScaling", detectorScaling)
        self._setOptionalValue("detectorStep", detectorStep)
        self._setOptionalValue("framesBufferSize", framesBufferSize)
        if roi:
            self._setOptionalValue("humanRelativeROI", roi.coreRectF)
        else:
            self.coreStreamParamsOpt.humanRelativeROIOpt.set(self.coreStreamParams.humanRelativeROI)

        if humanTrackingParams:
            self.coreStreamParamsOpt.humanTrackingParams = humanTrackingParams.coreHumanTrackingParamsOpt
            self.coreStreamParams.humanTrackingParams = humanTrackingParams.coreHumanTrackingParams
        else:
            humanParams = HumanTrackingParams(coreParams=self.coreStreamParams.humanTrackingParams)
            self.coreStreamParamsOpt.humanTrackingParams = humanParams.coreHumanTrackingParamsOpt

        self._setOptionalValue("killIntersectedIOUThreshold", killIntersectedIOUThreshold)
        self._setOptionalValue("minimalTrackLength", minimalTrackLength)
        self._setOptionalValue("scaledSize", scaledSize)
        self._setOptionalValue("skipFrames", skipFrames)
        self._setOptionalValue("trackingResulsBufferSize", trackingResultsBufferSize)
        self._setOptionalValue("useFrg", useFrg)

    def _setOptionalValue(self, attr, value):
        if value is None:
            value = self.coreStreamParams.__getattribute__(f"{attr}")
        else:
            self.coreStreamParams.__setattr__(f"{attr}", value)
        self.coreStreamParamsOpt.__getattribute__(f"{attr}Opt").set(value)

    @property
    def callbackBufferSize(self) -> int:
        return self.coreStreamParams.callbackBufferSize

    @callbackBufferSize.setter
    def callbackBufferSize(self, value: int):
        self._setOptionalValue("callbackBufferSize", value)

    @property
    def detectorScaling(self) -> bool:
        return self.coreStreamParams.detectorScaling

    @detectorScaling.setter
    def detectorScaling(self, value: bool):
        self._setOptionalValue("detectorScaling", value)

    @property
    def framesBufferSize(self) -> int:
        return self.coreStreamParams.framesBufferSize

    @framesBufferSize.setter
    def framesBufferSize(self, value: int):
        self._setOptionalValue("framesBufferSize", value)

    @property
    def detectorStep(self) -> int:
        return self.coreStreamParams.detectorStep

    @detectorStep.setter
    def detectorStep(self, value: int):
        self._setOptionalValue("detectorStep", value)

    @property
    def roi(self) -> Rect:
        rect = self.coreStreamParams.humanRelativeROI
        return Rect.fromCoreRect(rect)

    @roi.setter
    def roi(self, value: Rect):
        self._setOptionalValue("humanRelativeROI", value.coreRectF)

    @property
    def killIntersectedIOUThreshold(self) -> float:
        return self.coreStreamParams.killIntersectedIOUThreshold

    @killIntersectedIOUThreshold.setter
    def killIntersectedIOUThreshold(self, value: float):
        self._setOptionalValue("killIntersectedIOUThreshold", value)

    @property
    def humanTrackingParams(self) -> HumanTrackingParams:
        return HumanTrackingParams(coreParams=self.coreStreamParams.humanTrackingParams)

    @humanTrackingParams.setter
    def humanTrackingParams(self, value: HumanTrackingParams):
        self.coreStreamParamsOpt.humanTrackingParams = value.coreHumanTrackingParamsOpt
        self.coreStreamParams.humanTrackingParams = value.coreHumanTrackingParams

    @property
    def minimalTrackLength(self) -> int:
        return self.coreStreamParams.minimalTrackLength

    @minimalTrackLength.setter
    def minimalTrackLength(self, value: int):
        self._setOptionalValue("minimalTrackLength", value)

    @property
    def scaledSize(self) -> int:
        return self.coreStreamParams.scaledSize

    @scaledSize.setter
    def scaledSize(self, value: int):
        self._setOptionalValue("scaledSize", value)

    @property
    def skipFrames(self) -> int:
        return self.coreStreamParams.skipFrames

    @skipFrames.setter
    def skipFrames(self, value: int):
        self._setOptionalValue("skipFrames", value)

    @property
    def trackingResultsBufferSize(self) -> int:
        return self.coreStreamParams.trackingResulsBufferSize

    @trackingResultsBufferSize.setter
    def trackingResultsBufferSize(self, value: int):
        self._setOptionalValue("trackingResulsBufferSize", value)

    @property
    def useFrg(self) -> int:
        return self.coreStreamParams.useFrg

    @useFrg.setter
    def useFrg(self, value: int):
        self._setOptionalValue("useFrg", value)


TrackedObject = TypeVar("TrackedObject")
TrackedDetectionObject = TypeVar("TrackedDetectionObject")


class BaseTrackObject(Generic[TrackedObject, TrackedDetectionObject]):
    """Base class for detected on frame object"""

    def __init__(self, coreEstimation: TrackedObject, image: VLImage):
        self.coreEstimation = coreEstimation
        self.image = image

    @property
    def bbox(self) -> Rect:
        """Object bbox. It is a detector or tracker work result"""
        return Rect.fromCoreRect(self.coreEstimation.detection.getRawRect())  # type: ignore

    @property
    def lastDetectionFrame(self) -> int:
        """Last frame with detection"""
        return self.coreEstimation.lastDetectionFrameId  # type: ignore

    @property
    def firstFrame(self) -> int:
        """First frame with detection"""
        return self.coreEstimation.firstFrameId  # type: ignore

    @property
    def detection(self) -> TrackedObject | None:
        raise NotImplementedError

    def asDict(self) -> dict:
        return {
            "bbox": self.bbox.asDict(),
            "first_frame": self.firstFrame,
            "last_detection_frame": self.lastDetectionFrame,
            "detection": self.detection.asDict() if self.detection else None,  # type: ignore
        }

    def __repr__(self) -> str:
        return str(self.asDict())


class _NoDetection:
    """Placeholder for the cached honest detection that is absent (the track is made by the tracker, not the detector)."""

    __slots__ = ()


_NO_DETECTION = _NoDetection()


class _UnsetValue:
    """Placeholder for a cache slot that is not evaluated yet."""

    __slots__ = ()


_UNSET = _UnsetValue()


def _buildFaceDetectionFromTrackResult(coreFace: Face, image: VLImage, landmarks5: Landmarks5 | None) -> FaceDetection:
    """
    Build a face detection from a tracker result on the human tracking hot path.

    The result is the same as ``FaceDetection(coreFace, image)`` with a single Python call (the ``__init__`` chain is
    inlined): the bounding box is ``coreFace.detection``, a copy owned by the core face, not the tracker detection; the
    landmarks optionals are not re-read through pybind11 - the caller passes the ``landmarks5`` it set, ``landmarks68``
    is never set on a freshly built core face (both are pinned by ``tests/test_track_structures.py``, as is that both
    paths fill the same slots).

    Args:
        coreFace: core face built from the tracker detection
        image: original image
        landmarks5: landmarks5 set to ``coreFace.landmarks5_opt``, if any

    Returns:
        face detection
    """
    detection = object.__new__(FaceDetection)
    detection._coreEstimation = coreFace
    boundingBox = object.__new__(BoundingBox)
    boundingBox._coreEstimation = coreFace.detection
    detection.boundingBox = boundingBox
    detection._image = image
    detection.landmarks5 = landmarks5
    detection.landmarks68 = None
    return detection


def _buildBodyDetectionFromTrackResult(coreBody: Human, image: VLImage) -> BodyDetection:
    """
    Build a body detection from a tracker result on the human tracking hot path.

    The result is the same as ``BodyDetection(coreBody, image)`` with a single Python call (the ``__init__`` chain is
    inlined): the bounding box is ``coreBody.detection``, a copy owned by the core body, not the tracker detection.
    ``tests/test_track_structures.py`` checks that both paths fill the same slots.

    Args:
        coreBody: core body (Human) built from the tracker detection
        image: original image

    Returns:
        body detection
    """
    detection = object.__new__(BodyDetection)
    detection._coreEstimation = coreBody
    boundingBox = object.__new__(BoundingBox)
    boundingBox._coreEstimation = coreBody.detection
    detection.boundingBox = boundingBox
    detection._image = image
    return detection


class FaceTrack(BaseTrackObject[FaceTrackData, FaceDetection]):
    """
    Containers for face track detection

    Attributes:
        _detection: cached honest face detection; a non-detector track is cached
            as _NO_DETECTION, so the C++ isDetector flag is not re-fetched (a
            pybind11 round-trip) on every property access under load
    """

    __slots__ = ["_detection"]

    def __init__(self, coreEstimation, image):
        super().__init__(coreEstimation, image)
        self._detection: FaceDetection | _NoDetection | None = None

    @property
    def detection(self) -> FaceDetection | None:
        """Get honest face detection. This detection is a result of detector work (not tracker)"""
        detection = self._detection
        if detection is None:
            coreEstimation = self.coreEstimation
            if not coreEstimation.isDetector:
                self._detection = _NO_DETECTION
                return None
            # every pybind11 read is a round-trip, so each value is read once
            coreFace = Face(self.image.coreImage, coreEstimation.detection)
            coreLandmarks = coreEstimation.landmarks
            # all-zero landmarks mean "not estimated"; isValid() checks it in C++ instead of reading
            # every point through pybind11 (the tracker returns all-zero landmarks unless landmarks are enabled)
            if coreLandmarks.isValid():
                coreFace.landmarks5_opt.set(coreLandmarks)
                landmarks5 = Landmarks5(coreLandmarks)
            else:
                landmarks5 = None
            face = _buildFaceDetectionFromTrackResult(coreFace, self.image, landmarks5)
            self._detection = face
            return face
        if detection is _NO_DETECTION:
            return None
        return detection  # type: ignore[return-value]


class BodyTrack(BaseTrackObject[BodyTrackData, BodyDetection]):
    """
    Containers for track body detection

    Attributes:
        _detection: cached honest body detection; a non-detector track is cached
            as _NO_DETECTION, same as in FaceTrack
    """

    __slots__ = ["_detection"]

    def __init__(self, coreEstimation, image):
        super().__init__(coreEstimation, image)
        self._detection: BodyDetection | _NoDetection | None = None

    @property
    def detection(self) -> BodyDetection | None:
        """Get honest body detection. This detection is a result of detector work (not tracker)"""
        detection = self._detection
        if detection is None:
            coreEstimation = self.coreEstimation
            if not coreEstimation.isDetector:
                self._detection = _NO_DETECTION
                return None
            # every pybind11 read is a round-trip, so each value is read once
            coreBody = Human()
            coreBody.img = self.image.coreImage
            coreBody.detection = coreEstimation.detection
            body = _buildBodyDetectionFromTrackResult(coreBody, self.image)
            self._detection = body
            return body
        if detection is _NO_DETECTION:
            return None
        return detection  # type: ignore[return-value]


class HumanTrack:
    """
    Human track estimation on a frame

    Attributes:
        coreEstimation: core human track info for the frame
        image: frame image
        _face: cached face track wrapper; the wrappers are built once from the
            immutable per-frame C++ results instead of re-running the pybind11
            round-trips on every .face/.body access
        _body: cached body track wrapper, see _face
    """

    def __init__(self, coreEstimation: HumanTrackInfo, image: VLImage):
        self.coreEstimation = coreEstimation
        self.image = image
        self._face: FaceTrack | _UnsetValue | None = _UNSET
        self._body: BodyTrack | _UnsetValue | None = _UNSET

    @property
    def face(self) -> FaceTrack | None:
        """Face detection"""
        face = self._face
        if face is _UNSET:
            if not self.coreEstimation.faceOpt.isValid():
                face = None
            else:
                coreFace = self.coreEstimation.faceOpt.value()
                face = FaceTrack(coreFace, self.image) if coreFace else None
            self._face = face
        return face  # type: ignore[return-value]

    @property
    def body(self) -> BodyTrack | None:
        """Body detection"""
        body = self._body
        if body is _UNSET:
            if not self.coreEstimation.bodyOpt.isValid():
                body = None
            else:
                coreBody = self.coreEstimation.bodyOpt.value()
                body = BodyTrack(coreBody, self.image) if coreBody else None
            self._body = body
        return body  # type: ignore[return-value]

    @property
    def trackId(self) -> int:
        """Track id"""
        return self.coreEstimation.trackId

    def asDict(self) -> dict:
        return {
            "track_id": self.coreEstimation.trackId,
            "face": self.face.asDict() if self.face else None,
            "body": self.body.asDict() if self.body else None,
        }

    def __repr__(self) -> str:
        return str(self.asDict())


class TrackingResult:
    """
    Tracking result by a frame

    Attributes:
        coreResult: core per-frame tracking result (immutable)
        _humanTracks: cached list of HumanTrack wrappers
        _image: cached VLImage wrapper of the frame
        _startTracks: cached list of started track ids
        _endTracks: cached list of ended track ids

    The wrappers and id lists are built once from the immutable per-frame core result instead of
    re-running the pybind11 round-trips on every access.
    """

    def __init__(self, coreResult: PyTrackingResult):
        self.coreResult = coreResult
        self._humanTracks: list[HumanTrack] | None = None
        self._image: VLImage | None = None
        self._startTracks: list[int] | None = None
        self._endTracks: list[int] | None = None

    @property
    def image(self) -> VLImage:
        """Frame of this tracking, pinned by the worker that produced the result"""
        if self._image is None:
            self._image = VLImage(self.coreResult.image)
        return self._image

    @image.setter
    def image(self, image: VLImage) -> None:
        """Pin the result to a given wrapper of the input frame"""
        self._image = image

    @property
    def streamId(self) -> int:
        """Get stream id"""
        return self.coreResult.streamId

    @property
    def frameId(self):
        """Get frame id"""
        return self.coreResult.frameId

    @property
    def humanTracks(self) -> list[HumanTrack]:
        """Get all human tracks"""
        if self._humanTracks is None:
            self._humanTracks = [HumanTrack(humanTrack, self.image) for humanTrack in self.coreResult.humanTracks]
        return self._humanTracks

    @property
    def startTracks(self) -> list[int]:
        """Get a started track id list (cached: the per-frame core result is immutable)."""
        if self._startTracks is None:
            self._startTracks = [data.trackId for data in self.coreResult.trackStart]
        return self._startTracks

    @property
    def endTracks(self) -> list[int]:
        """Get an ended track id list (cached: the per-frame core result is immutable)."""
        if self._endTracks is None:
            self._endTracks = [data.trackId for data in self.coreResult.trackEnd]
        return self._endTracks

    def asDict(self) -> dict:
        return {
            "human_tracks": [ht.asDict() for ht in self.humanTracks],
            "end_tracks": self.endTracks,
            "start_tracks": self.startTracks,
        }

    def __repr__(self) -> str:
        return str(self.asDict())
