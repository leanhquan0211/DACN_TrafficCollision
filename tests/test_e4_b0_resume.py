import unittest
from scripts.resume_e4_b0_training import restored_stopper


class ResumeStoppingTests(unittest.TestCase):
    def test_early_checkpoint_preserves_best_and_delayed_start(self):
        stop=restored_stopper({'stopper':{'best_fitness':.28,'best_epoch':3}})
        self.assertEqual((stop.best_fitness,stop.best_epoch),(.28,3))
        for epoch in range(4,31):self.assertFalse(stop(epoch,.27))
        self.assertTrue(stop(31,.27))

    def test_later_checkpoint_does_not_reset_patience_on_resume(self):
        stop=restored_stopper({'stopper':{'best_fitness':.5,'best_epoch':41}})
        self.assertFalse(stop(50,.49))
        self.assertTrue(stop(51,.49))


if __name__=='__main__':unittest.main()
