import unittest

from predictive_guard.visual_contact import MaterialPrior,contact_decision


class VisualContactTests(unittest.TestCase):
    def test_rigid_unexpected_contact_remains_risk(self):
        prior = MaterialPrior('ceramic',.05,.3,False,'rigid',(.1,20.),'test visual prior')
        self.assertEqual(contact_decision(prior,True,.1)['status'],'risk')
        self.assertFalse(prior.mass_is_measured)

    def test_fabric_requires_explicit_contact_conditions(self):
        prior = MaterialPrior('fabric',.05,.3,False,'flexible',(.02,3.),'test visual prior')
        self.assertEqual(contact_decision(prior,True,.08)['status'],'unknown')
        self.assertEqual(contact_decision(prior,True,.08,True,True)['status'],'safe')
        self.assertEqual(contact_decision(prior,True,.8,True,True)['status'],'unknown')
        self.assertEqual(contact_decision(prior,True,.08,True,False)['status'],'unknown')

    def test_uncertain_material_or_geometry_cannot_allow_contact(self):
        prior = MaterialPrior('unknown',0.,.1,True,'unknown',None,'test ambiguity')
        self.assertEqual(contact_decision(prior,True,.01,True,True)['status'],'unknown')
        prior = MaterialPrior('fabric',.05,.3,False,'flexible',(.02,3.),'test visual prior')
        self.assertEqual(contact_decision(prior,True,.01,True,True,.1)['status'],'unknown')


if __name__=='__main__':
    unittest.main()
