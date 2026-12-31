import ctypes
import mmap
import os
import struct
import sys
import unittest
from unittest.mock import patch
import uuid

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from ac_shared_memory import AcSharedMemory
from capture_clock import capture_time_us


@unittest.skipUnless(sys.platform == 'win32', 'Windows shared memory integration')
class AcSharedMemoryTests(unittest.TestCase):
    def setUp(self):
        self.prefix = r'Local\ACLA-test-' + uuid.uuid4().hex
        self.reader = AcSharedMemory(prefix=self.prefix)
        self.addCleanup(self.reader.close)

    def start_game(self):
        def page(name, size):
            mapping = mmap.mmap(-1, size, tagname=self.prefix + '_' + name)
            self.addCleanup(mapping.close)
            return mapping

        # AC's packed Windows SDK offsets, independent of the reader's decoder.
        self.physics = page('physics', 592)
        struct.pack_into('<if', self.physics, 0, 410, 0.75)
        struct.pack_into('<i', self.physics, 16, 4)
        struct.pack_into('<f', self.physics, 28, 126.5)
        struct.pack_into('<4f', self.physics, 88, 26, 27, 28, 29)
        struct.pack_into('<i', self.physics, 244, 4)
        struct.pack_into('<f', self.physics, 288, float('nan'))
        struct.pack_into('<f3f', self.physics, 564, 0.625, -1, 2, 35)
        self.graphics = page('graphics', 304)
        struct.pack_into('<iii', self.graphics, 0, 91, 2, 0)
        struct.pack_into('<iii', self.graphics, 132, 3, 1, 65001)
        struct.pack_into('<f3f', self.graphics, 248, 0.5, 150, 12, -75)
        self.static = page('static', 688)
        for offset, text in [(0, '1.7'), (30, '1.16.4'), (68, 'ks_mazda_mx5_cup'),
                             (134, 'ks_nurburgring'), (200, 'Zoë'), (524, 'layout_gp')]:
            self.static.seek(offset)
            self.static.write(text.encode('utf-16-le'))

    def test_waits_for_a_live_session_and_reads_distinct_physics_packets(self):
        self.assertIsNone(self.reader.snapshot())
        self.start_game()
        for status in (0, 1, 3):
            struct.pack_into('<i', self.graphics, 4, status)
            self.assertIsNone(self.reader.snapshot())
        struct.pack_into('<i', self.graphics, 4, 2)
        before = capture_time_us()
        packet = self.reader.snapshot()
        self.assertEqual(packet['type'], 'sample')
        self.assertGreaterEqual(packet['capturedAtUs'], before)
        self.assertLessEqual(packet['capturedAtUs'], capture_time_us())
        expected = {
            'Physics': {
                'packetId': 410, 'gas': 0.75, 'gear': 4, 'speedKmh': 126.5,
                'numberOfTyresOut': 4,
                'wheelsPressure': [26, 27, 28, 29], 'brakeBias': 0.625, 'localVelocity': [-1, 2, 35],
            },
            'Graphics': {
                'packetId': 91, 'completedLaps': 3, 'iCurrentTime': 65001,
                'normalizedCarPosition': 0.5, 'carCoordinates': [150, 12, -75],
            },
            'Static': {
                'acVersion': '1.16.4', 'carModel': 'ks_mazda_mx5_cup',
                'track': 'ks_nurburgring', 'trackConfiguration': 'layout_gp', 'playerName': 'Zoë',
            },
        }
        for name, fields in expected.items():
            page = packet['sharedMemory'][name]
            self.assertEqual({key: page[key] for key in fields}, fields)
        self.assertNotIn('airTemp', packet['sharedMemory']['Physics'])
        self.assertIsNone(self.reader.snapshot())
        struct.pack_into('<i', self.physics, 0, 411)
        self.assertEqual(self.reader.snapshot()['sharedMemory']['Physics']['packetId'], 411)

    def test_rejects_competizione_graphics_with_the_same_mapping_name(self):
        self.start_game()
        # ACC writes an active car count where AC writes the player's X coordinate.
        struct.pack_into('<i', self.graphics, 252, 2)
        with self.assertRaisesRegex(ValueError, 'Competizione'):
            self.reader.snapshot()

    def test_retries_when_the_game_updates_a_page_during_the_copy(self):
        self.start_game()
        read = ctypes.string_at

        def advance_physics(address, size):
            data = read(address, size)
            if size == 592:
                struct.pack_into('<i', self.physics, 0, 411)
            return data

        with patch('ac_shared_memory.ctypes.string_at', side_effect=advance_physics):
            self.assertIsNone(self.reader.snapshot())
        self.assertEqual(self.reader.snapshot()['sharedMemory']['Physics']['packetId'], 411)

    def test_releases_a_stale_view_after_game_exit_without_an_off_packet(self):
        self.start_game()
        self.assertIsNotNone(self.reader.snapshot())
        self.physics.close()
        self.graphics.close()
        self.static.close()
        self.reader.last_update -= 2
        self.assertIsNone(self.reader.snapshot())
        self.assertEqual(self.reader.snapshot()['sharedMemory'], {'Graphics': {'status': 0}})
        self.assertIsNone(self.reader.snapshot())

    def test_changed_layout_ends_the_recording_before_another_car_position_is_published(self):
        self.start_game()
        self.assertIsNotNone(self.reader.snapshot())
        self.static[524:542] = 'layout_gt'.encode('utf-16-le')
        struct.pack_into('<i', self.physics, 0, 411)
        self.assertEqual(self.reader.snapshot()['sharedMemory'], {'Graphics': {'status': 0}})
        self.assertIsNone(self.reader.snapshot())

    def test_status_changes_emit_once_without_stale_physics_and_allow_resume(self):
        self.start_game()
        self.assertIsNotNone(self.reader.snapshot())
        for next_packet_id, status in enumerate((3, 1, 0), start=411):
            struct.pack_into('<i', self.graphics, 4, status)
            self.assertEqual(self.reader.snapshot(), {
                'type': 'sample', 'sharedMemory': {'Graphics': {'status': status}},
            })
            self.assertIsNone(self.reader.snapshot())
            if status != 0:
                struct.pack_into('<i', self.graphics, 4, 2)
                struct.pack_into('<i', self.physics, 0, next_packet_id)
                resumed = self.reader.snapshot()['sharedMemory']
                self.assertEqual(resumed['Graphics']['status'], 2)
                self.assertEqual(resumed['Physics']['packetId'], next_packet_id)


if __name__ == '__main__':
    unittest.main()
