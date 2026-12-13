"""System One uploaded images, references and bounded multipart framing."""
import base64
import io
import json
import unittest
from email.message import Message
from unittest import mock

from PIL import Image

from serve.decision import assets, systemone

HEADER = "TypeSafe-Danger-Zone-Images"
FORM = 'multipart/form-data; boundary="upload-1"'


def picture(fmt="PNG", size=(280, 280)):
    out = io.BytesIO()
    Image.new("RGB", size, "blue").save(out, format=fmt)
    return out.getvalue()


def inline(raw, fmt="png"):
    return {"format": fmt, "data_base64": base64.b64encode(raw).decode("ascii")}


def multipart(body, *files):
    def part(name, media, value):
        return (f'--upload-1\r\nContent-Disposition: form-data; name="{name}"\r\n'
                f'Content-Type: {media}\r\n\r\n').encode() + value + b"\r\n"
    return (part("request", "application/json", json.dumps(body).encode()) +
            b"".join(part(*file) for file in files) + b"--upload-1--\r\n")


class Assets(unittest.TestCase):
    def setUp(self):
        self.headers = Message()
        self.headers["Content-Type"] = FORM
        self.headers[HEADER] = "true"
        self.raw = picture()
        self.file = ("frame", "image/png", self.raw)
        self.body = {"state": "#cam", "questions": {"one": {"type": "noul"}},
                     "assets": {"#cam": {"type": "image", "part": "frame"}}}

    def parse(self, body):
        req, files = assets.request(body, self.headers)
        return systemone.parse(req, files)

    def test_part_wins_and_is_not_reencoded(self):
        self.body["assets"]["#cam"]["data_base64"] = "not used"
        parsed = self.parse(multipart(self.body, self.file))
        self.assertEqual(parsed[7].images["#cam"], self.raw)
        self.assertEqual(len(list(parsed[7].groups(parsed[1]))), 1)

    def test_invalid_uploads(self):
        good = multipart(self.body, self.file)
        for data in (good[:-4], multipart(self.body), multipart(self.body, self.file, self.file),
                     multipart(self.body, self.file, ("other", "image/png", self.raw)),
                     good.replace(b"image/png", b"text/html"), good.replace(b'"request"', b'"body"'),
                     good.replace(b'"frame"', b'"unknown"', 1)):
            with self.assertRaises(ValueError):
                self.parse(data)
        self.body["assets"]["#other"] = {"part": "frame"}
        with self.assertRaisesRegex(ValueError, "reused"):
            self.parse(multipart(self.body, self.file))
        del self.headers[HEADER]
        with self.assertRaisesRegex(ValueError, HEADER):
            self.parse(good)

    def test_inline_and_expansion_limits(self):
        for spec in (inline(self.raw, "jpeg"), inline(b"not an image"), inline(picture(size=(279, 300))),
                     {"format": "png", "data_base64": "data:image/png;base64,AAAA"},
                     {"part": "file:///does/not/exist"}, {"url": "https://example.org"}):
            with self.assertRaises(ValueError):
                systemone.parse({**self.body, "assets": {"#cam": spec}})
        self.body["assets"]["#cam"] = inline(self.raw)
        with (mock.patch.object(assets, "BODY_MAX", len(self.raw) + 90),
              self.assertRaisesRegex(ValueError, "expanded")):
            systemone.parse({**self.body, "state": ["#cam", "#cam"]})
        with self.assertRaisesRegex(ValueError, "unused"):
            systemone.parse({**self.body, "state": {"#cam": "no reference"}})
        with self.assertRaisesRegex(ValueError, "images"):
            systemone.parse({**self.body, "images": ["local.bmp"]})

    def test_nested_values_only_and_references_repeated_in_order(self):
        jpeg = picture("JPEG")
        req = {"state": {"#cam": ["#camera", "then #cam! #camera"]},
               "assets": {"#cam": inline(self.raw), "#camera": inline(jpeg, "jpg")},
               "questions": {"#cam": {"type": "noul", "criteria": {"true": "yes"}}}}
        parsed = systemone.parse(req)
        layout = parsed[7]
        self.assertIn('"#cam":', layout.turns["#cam"][0])
        self.assertEqual(next(layout.groups(parsed[1]))[0], (jpeg, self.raw, jpeg))

    def test_a_siblings_image_cannot_answer_a_box(self):
        self.body.update(state="plain text", assets={"#cam": inline(self.raw)}, questions={
            "one": {"type": "noul", "instructions": "#cam"}, "other": {"type": "box"}})
        with self.assertRaisesRegex(ValueError, "box needs"):
            systemone.parse(self.body)
